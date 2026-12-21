#include "uka/glimmer_json.hpp"

#include <cmath>
#include <cstdlib>
#include <limits>

namespace uka::glimmer {
namespace {

bool is_digit(char c) { return c >= '0' && c <= '9'; }

int hex_value(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

class Parser {
public:
    Parser(std::string_view text, const JsonLimits& limits) : text_(text), limits_(limits) {}

    bool parse(JsonValue& out, std::string& error) {
        skip_space();
        if (!parse_value(out, 0)) {
            error = error_;
            return false;
        }
        skip_space();
        if (pos_ != text_.size()) {
            error = describe("trailing content after top-level JSON value");
            return false;
        }
        return true;
    }

private:
    std::string describe(const char* what) const {
        return std::string(what) + " at byte " + std::to_string(pos_);
    }

    bool fail(const char* what) {
        if (error_.empty()) error_ = describe(what);
        return false;
    }

    bool eof() const { return pos_ >= text_.size(); }
    char peek() const { return text_[pos_]; }

    void skip_space() {
        while (!eof()) {
            const char c = peek();
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    bool count_value() {
        if (++values_ > limits_.max_values) return fail("JSON value count limit exceeded");
        return true;
    }

    bool parse_value(JsonValue& out, size_t depth) {
        if (depth > limits_.max_depth) return fail("JSON nesting depth limit exceeded");
        if (!count_value()) return false;
        if (eof()) return fail("unexpected end of JSON input");
        const char c = peek();
        switch (c) {
        case '{': return parse_object(out, depth);
        case '[': return parse_array(out, depth);
        case '"':
            out.type = JsonValue::Type::kString;
            return parse_string(out.string);
        case 't':
            if (text_.substr(pos_, 4) != "true") return fail("invalid literal");
            pos_ += 4;
            out.type = JsonValue::Type::kBool;
            out.boolean = true;
            return true;
        case 'f':
            if (text_.substr(pos_, 5) != "false") return fail("invalid literal");
            pos_ += 5;
            out.type = JsonValue::Type::kBool;
            out.boolean = false;
            return true;
        case 'n':
            if (text_.substr(pos_, 4) != "null") return fail("invalid literal");
            pos_ += 4;
            out.type = JsonValue::Type::kNull;
            return true;
        default:
            if (c == '-' || is_digit(c)) return parse_number(out);
            return fail("unexpected character");
        }
    }

    bool parse_object(JsonValue& out, size_t depth) {
        out.type = JsonValue::Type::kObject;
        ++pos_; // '{'
        skip_space();
        if (!eof() && peek() == '}') {
            ++pos_;
            return true;
        }
        for (;;) {
            skip_space();
            if (eof() || peek() != '"') return fail("expected object key");
            std::string key;
            if (!parse_string(key)) return false;
            // Duplicate keys would let a hostile header shadow a validated
            // tensor entry; reject instead of keeping first/last.
            for (const auto& member : out.object) {
                if (member.first == key) return fail("duplicate object key");
            }
            skip_space();
            if (eof() || peek() != ':') return fail("expected ':' after object key");
            ++pos_;
            skip_space();
            JsonValue value;
            if (!parse_value(value, depth + 1)) return false;
            out.object.emplace_back(std::move(key), std::move(value));
            skip_space();
            if (eof()) return fail("unterminated object");
            if (peek() == ',') {
                ++pos_;
                continue;
            }
            if (peek() == '}') {
                ++pos_;
                return true;
            }
            return fail("expected ',' or '}' in object");
        }
    }

    bool parse_array(JsonValue& out, size_t depth) {
        out.type = JsonValue::Type::kArray;
        ++pos_; // '['
        skip_space();
        if (!eof() && peek() == ']') {
            ++pos_;
            return true;
        }
        for (;;) {
            skip_space();
            JsonValue value;
            if (!parse_value(value, depth + 1)) return false;
            out.array.push_back(std::move(value));
            skip_space();
            if (eof()) return fail("unterminated array");
            if (peek() == ',') {
                ++pos_;
                continue;
            }
            if (peek() == ']') {
                ++pos_;
                return true;
            }
            return fail("expected ',' or ']' in array");
        }
    }

    bool parse_string(std::string& out) {
        ++pos_; // '"'
        out.clear();
        for (;;) {
            if (eof()) return fail("unterminated string");
            const char c = peek();
            if (c == '"') {
                ++pos_;
                return true;
            }
            if (static_cast<unsigned char>(c) < 0x20) return fail("raw control character in string");
            if (c != '\\') {
                out.push_back(c);
                ++pos_;
                if (out.size() > limits_.max_string_bytes) return fail("string length limit exceeded");
                continue;
            }
            ++pos_; // '\\'
            if (eof()) return fail("unterminated escape");
            const char esc = peek();
            ++pos_;
            switch (esc) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                uint32_t cp = 0;
                if (!parse_hex4(cp)) return false;
                if (cp >= 0xD800 && cp <= 0xDBFF) {
                    if (text_.substr(pos_, 2) != "\\u") return fail("unpaired high surrogate");
                    pos_ += 2;
                    uint32_t low = 0;
                    if (!parse_hex4(low)) return false;
                    if (low < 0xDC00 || low > 0xDFFF) return fail("invalid low surrogate");
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                    return fail("unpaired low surrogate");
                }
                append_utf8(out, cp);
                break;
            }
            default: return fail("invalid escape sequence");
            }
            if (out.size() > limits_.max_string_bytes) return fail("string length limit exceeded");
        }
    }

    bool parse_hex4(uint32_t& out) {
        if (pos_ + 4 > text_.size()) return fail("truncated \\u escape");
        out = 0;
        for (int i = 0; i < 4; ++i) {
            const int v = hex_value(text_[pos_ + static_cast<size_t>(i)]);
            if (v < 0) return fail("invalid \\u escape digit");
            out = (out << 4) | static_cast<uint32_t>(v);
        }
        pos_ += 4;
        return true;
    }

    bool parse_number(JsonValue& out) {
        const size_t start = pos_;
        bool negative = false;
        if (peek() == '-') {
            negative = true;
            ++pos_;
        }
        if (eof() || !is_digit(peek())) return fail("expected digit in number");
        if (peek() == '0') {
            ++pos_;
            if (!eof() && is_digit(peek())) return fail("leading zero in number");
        } else {
            while (!eof() && is_digit(peek())) ++pos_;
        }
        bool integral = true;
        if (!eof() && peek() == '.') {
            integral = false;
            ++pos_;
            if (eof() || !is_digit(peek())) return fail("expected fraction digit");
            while (!eof() && is_digit(peek())) ++pos_;
        }
        if (!eof() && (peek() == 'e' || peek() == 'E')) {
            integral = false;
            ++pos_;
            if (!eof() && (peek() == '+' || peek() == '-')) ++pos_;
            if (eof() || !is_digit(peek())) return fail("expected exponent digit");
            while (!eof() && is_digit(peek())) ++pos_;
        }
        const std::string_view token = text_.substr(start, pos_ - start);
        out.type = JsonValue::Type::kNumber;
        out.is_integer = integral;
        if (integral) {
            // Accumulate without going through a double so that 64-bit byte
            // offsets stay exact; overflow is a hard error.
            uint64_t magnitude = 0;
            const uint64_t kMax = negative ? (uint64_t{1} << 63) : (uint64_t{1} << 63) - 1;
            for (char c : token) {
                if (c == '-') continue;
                const uint64_t digit = static_cast<uint64_t>(c - '0');
                if (magnitude > (kMax - digit) / 10) return fail("integer out of range");
                magnitude = magnitude * 10 + digit;
            }
            out.integer = negative ? static_cast<int64_t>(0 - magnitude) : static_cast<int64_t>(magnitude);
            out.number = static_cast<double>(out.integer);
        } else {
            const std::string text(token);
            char* end = nullptr;
            const double value = std::strtod(text.c_str(), &end);
            if (end != text.c_str() + text.size()) return fail("invalid number");
            if (!std::isfinite(value)) return fail("non-finite number");
            out.integer = 0;
            out.number = value;
        }
        return true;
    }

    std::string_view text_;
    JsonLimits limits_;
    size_t pos_ = 0;
    size_t values_ = 0;
    std::string error_;
};

} // namespace

JsonValue::JsonValue() = default;
JsonValue::JsonValue(const JsonValue& other) = default;
JsonValue::JsonValue(JsonValue&& other) noexcept = default;
JsonValue& JsonValue::operator=(const JsonValue& other) = default;
JsonValue& JsonValue::operator=(JsonValue&& other) noexcept = default;
JsonValue::~JsonValue() = default;

const JsonValue* JsonValue::find(std::string_view key) const {
    if (type != Type::kObject) return nullptr;
    for (const auto& member : object) {
        if (member.first == key) return &member.second;
    }
    return nullptr;
}

bool parse_json(std::string_view text, JsonValue& out, std::string& error,
                const JsonLimits& limits) {
    out = JsonValue{};
    Parser parser(text, limits);
    return parser.parse(out, error);
}

} // namespace uka::glimmer
