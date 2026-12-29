#pragma once

#include <algorithm>
#include <cstddef>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#if defined(__SSE2__) && !defined(__HIP_DEVICE_COMPILE__)
#include <bit>
#include <emmintrin.h>
#endif

namespace uka {

// Inside a string the parser and escaper have the same three boundaries.
// Copy unescaped spans as bytes, including UTF-8. Never read past end.
inline const char* json_string_boundary(const char* p, const char* end) {
#if defined(__SSE2__) && !defined(__HIP_DEVICE_COMPILE__)
    while (end - p >= 16) {
        const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
        const __m128i ctrl = _mm_cmpeq_epi8(_mm_min_epu8(bytes, _mm_set1_epi8(31)), bytes);
        const __m128i quote = _mm_cmpeq_epi8(bytes, _mm_set1_epi8('"'));
        const __m128i slash = _mm_cmpeq_epi8(bytes, _mm_set1_epi8('\\'));
        const unsigned mask = _mm_movemask_epi8(_mm_or_si128(ctrl, _mm_or_si128(quote, slash)));
        if (mask) return p + std::countr_zero(mask);
        p += 16;
    }
#endif
    while (p < end && static_cast<unsigned char>(*p) >= 0x20 && *p != '"' && *p != '\\') ++p;
    return p;
}

// ---- Minimal Zero-Dependency JSON Parser & Escaper (-fno-exceptions safe) ----
inline std::string json_escape(const std::string& s) {
    const char* p = s.data();
    const char* end = p + s.size();
    const char* stop = json_string_boundary(p, end);
    if (stop == end) return s;
    std::string out;
    out.reserve(s.size() + 16);
    for (;;) {
        if (p != stop) out.append(p, size_t(stop - p));
        if (stop == end) break;
        unsigned char c = static_cast<unsigned char>(*stop);
        p = stop + 1;
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                out += buf;
        }
        stop = json_string_boundary(p, end);
    }
    return out;
}

inline void append_utf8(std::string& out, uint32_t cp) {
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
    bool is_float = false;
    std::string integer_text;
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

    // Optional API fields may be serialized as null instead of omitted.
    const JsonVal* get_non_null(const char* key) const {
        const auto* value = get(key);
        return value && value->type != Null ? value : nullptr;
    }

    JsonVal* get_mut(const char* key) {
        if (type != Object) return nullptr;
        for (size_t i = 0; i < obj_keys.size(); ++i) {
            if (obj_keys[i] == key) return &obj_vals[i];
        }
        return nullptr;
    }
};

inline std::string json_canonical(const JsonVal& v) {
    switch (v.type) {
        case JsonVal::Null: return "null";
        case JsonVal::Bool: return v.bval ? "true" : "false";
        case JsonVal::Number: {
            if (!v.integer_text.empty()) return v.integer_text;
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%.17g", v.nval);
            return buf;
        }
        case JsonVal::String: return "\"" + json_escape(v.sval) + "\"";
        case JsonVal::Array: {
            std::string out = "[";
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) out += ',';
                out += json_canonical(v.arr[i]);
            }
            out += ']';
            return out;
        }
        case JsonVal::Object: {
            std::vector<size_t> order(v.obj_keys.size());
            for (size_t i = 0; i < order.size(); ++i) order[i] = i;
            std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                return v.obj_keys[a] < v.obj_keys[b];
            });
            std::string out = "{";
            bool first = true;
            for (size_t i : order) {
                if (!first) out += ',';
                first = false;
                out += "\"" + json_escape(v.obj_keys[i]) + "\":" + json_canonical(v.obj_vals[i]);
            }
            out += '}';
            return out;
        }
    }
    return "null";
}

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
            const char* stop = json_string_boundary(p, end);
            if (stop != p) out.append(p, size_t(stop - p));
            p = stop;
            if (p == end) return false;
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
                        if (cp >= 0xD800u && cp <= 0xDFFFu) return false;
                        append_utf8(out, cp);
                        break;
                    }
                    default: return false;
                }
            } else {
                return false; // Unescaped control byte.
            }
        }
        return false;
    }

    static constexpr int kMaxDepth = 64;

    bool parse_value(JsonVal& out, int depth = 0) {
        skip_ws();
        if (p >= end) return false;
        char c = *p;
        if (c == '\"') {
            out.type = JsonVal::String;
            return parse_string(out.sval);
        }
        if (c == '{') {
            if (depth >= kMaxDepth) return false;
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
                if (!parse_value(val, depth + 1)) return false;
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
            if (depth >= kMaxDepth) return false;
            ++p;
            out.type = JsonVal::Array;
            skip_ws();
            if (p < end && *p == ']') { ++p; return true; }
            while (p < end) {
                JsonVal val;
                if (!parse_value(val, depth + 1)) return false;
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
            // strtod also accepts hexadecimal numbers, leading zeros and
            // trailing decimal points. Validate JSON grammar before conversion.
            auto begin = p;
            auto digits = [&] {
                auto start = p;
                while (p < end && *p >= '0' && *p <= '9') ++p;
                return p != start;
            };
            if (*p == '-') ++p;
            if (p < end && *p == '0') ++p;
            else if (!digits()) return false;
            if (p < end && *p == '.') {
                out.is_float = true;
                ++p;
                if (!digits()) return false;
            }
            if (p < end && (*p == 'e' || *p == 'E')) {
                out.is_float = true;
                ++p;
                if (p < end && (*p == '+' || *p == '-')) ++p;
                if (!digits()) return false;
            }
            auto parsed = std::from_chars(begin, p, out.nval);
            if (parsed.ec != std::errc() || parsed.ptr != p || !std::isfinite(out.nval)) return false;
            if (!out.is_float) out.integer_text = out.nval == 0 ? "0" : std::string(begin, p);
            out.type = JsonVal::Number;
            return true;
        }
        return false;
    }
};

inline bool parse_json_document(const std::string& text, JsonVal& out) {
    JsonParser parser{text.data(), text.data() + text.size()};
    if (!parser.parse_value(out)) return false;
    parser.skip_ws();
    return parser.p == parser.end;
}

// Return length of complete valid UTF-8 prefix of s (so incomplete trailing multi-byte char stays buffered).
inline size_t utf8_complete_prefix_len(const std::string& s) {
    const size_t n = s.size();
    if (n == 0) return 0;
    size_t i = n;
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

} // namespace uka
