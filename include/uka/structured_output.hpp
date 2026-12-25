#pragma once
#include "uka/common_sampling.hpp"
#include "uka/server_json.hpp"
#include <array>
#include <charconv>
#include <memory>
#include <string_view>
#include <unordered_set>

namespace uka::structured {
using namespace std::string_view_literals;

inline bool fields(const JsonVal &v, std::initializer_list<std::string_view> names) {
    if (v.type != JsonVal::Object) return false;
    std::unordered_set<std::string_view> seen;
    for (auto &k : v.obj_keys)
        if (std::ranges::find(names, k) == names.end() || !seen.insert(k).second) return false;
    return true;
}

// The compiled tree is immutable while any parser frame references it.
struct Schema {
    std::string type = "any";
    std::vector<std::string> keys, quoted_keys, literals;
    std::vector<Schema> children;
    std::vector<bool> required;
    bool closed = false, ordered = false;

    bool compile(const JsonVal &v, bool strict, int depth = 1) {
        auto t = v.get("type");
        if (!t || t->type != JsonVal::String || depth > 10) return false;
        type = t->sval;
        for (auto name : {"description", "title"})
            if (auto x = v.get(name); x && x->type != JsonVal::String) return false;
        if (type == "object") {
            if (!fields(v,
                        {"type", "title", "description", "properties", "required", "additionalProperties"}))
                return false;
            auto p = v.get("properties"), a = v.get("additionalProperties"), r = v.get("required");
            if (a && a->type != JsonVal::Bool) return false;
            closed = a && !a->bval;
            ordered = strict;
            if (strict && (!closed || !p)) return false;
            if (p) {
                if (p->type != JsonVal::Object) return false;
                std::unordered_set<std::string_view> seen;
                for (size_t i = 0; i < p->obj_keys.size(); ++i) {
                    auto &key = p->obj_keys[i];
                    if (!seen.insert(key).second ||
                        !children.emplace_back().compile(p->obj_vals[i], strict, depth + 1))
                        return false;
                    keys.push_back(key);
                    quoted_keys.push_back("\"" + json_escape(key) + "\"");
                }
            }
            required.resize(keys.size());
            if (r) {
                if (r->type != JsonVal::Array) return false;
                for (auto &k : r->arr) {
                    if (k.type != JsonVal::String) return false;
                    auto it = std::ranges::find(keys, k.sval);
                    if (it == keys.end() || required[it - keys.begin()]) return false;
                    required[it - keys.begin()] = true;
                }
            }
            return !strict || std::ranges::find(required, false) == required.end();
        }
        if (type == "array") {
            auto items = v.get("items");
            return fields(v, {"type", "title", "description", "items"}) && items &&
                   children.emplace_back().compile(*items, strict, depth + 1);
        }
        if (!fields(v, {"type", "title", "description", "enum"})) return false;
        if (type != "string" && type != "boolean" && type != "number" && type != "integer" && type != "null")
            return false;
        if (auto e = v.get("enum")) {
            if (e->type != JsonVal::Array || e->arr.empty() || e->arr.size() > 1000) return false;
            for (auto &x : e->arr) {
                if (type == "string"    ? x.type != JsonVal::String
                    : type == "boolean" ? x.type != JsonVal::Bool
                    : type == "null"    ? x.type != JsonVal::Null
                                        : x.type != JsonVal::Number || !std::isfinite(x.nval) ||
                                              (type == "integer" && std::trunc(x.nval) != x.nval))
                    return false;
                auto literal = json_canonical(x);
                if (x.type == JsonVal::Number) {
                    // The request DOM stores doubles. Reject unsafe integers.
                    if (std::abs(x.nval) >= 0x1p53) return false;
                    char buf[64];
                    auto result = std::to_chars(buf, buf + sizeof buf, x.nval == 0 ? 0.0 : x.nval);
                    if (result.ec != std::errc{}) return false;
                    literal.assign(buf, result.ptr);
                }
                if (std::ranges::find(literals, literal) != literals.end()) return false;
                literals.push_back(std::move(literal));
            }
        }
        return true;
    }
};

class State {
    enum Phase {
        Value,
        FirstKey,
        Key,
        Colon,
        FirstItem,
        After,
        Done,
        String,
        Literal,
        Minus,
        Zero,
        Digits,
        Dot,
        Fraction,
        Exp,
        Sign,
        Exponent
    };
    struct Frame {
        const Schema *schema;
        bool object;
        std::vector<bool> used;
        bool remaining() const { return !schema->closed || std::ranges::find(used, false) != used.end(); }
        bool complete() const {
            for (size_t i = 0; i < used.size(); ++i)
                if (!used[i] && schema->required[i]) return false;
            return true;
        }
    };
    static inline const Schema any{};
    std::vector<Frame> stack;
    const Schema *expected;
    Phase phase = Value;
    std::string prefix;
    bool key = false, escape = false, low = false;
    unsigned utf = 0, min_byte = 128, max_byte = 191, hex = 0, code = 0;

    bool finish() {
        phase = stack.empty() ? Done : After;
        prefix.clear();
        return true;
    }
    bool close() {
        stack.pop_back();
        return finish();
    }
    bool string_byte(unsigned char c) {
        if (utf) {
            if (c < min_byte || c > max_byte) return false;
            --utf;
            min_byte = 128;
            max_byte = 191;
        } else if (hex) {
            if (c >= '0' && c <= '9')
                code = code * 16 + c - '0';
            else if ((c | 32) >= 'a' && (c | 32) <= 'f')
                code = code * 16 + (c | 32) - 'a' + 10;
            else
                return false;
            if (--hex == 2 && (low ? code < 0xdc || code > 0xdf : code >= 0xdc && code <= 0xdf)) return false;
            if (!hex) low = code >= 0xd800 && code <= 0xdbff;
        } else if (escape) {
            escape = false;
            if (c == 'u') {
                hex = 4;
                code = 0;
            } else if (low || "\"\\/bfnrt"sv.find(c) == std::string_view::npos)
                return false;
        } else if (c == '\\')
            escape = true;
        else if (low || c < 32)
            return false;
        else if (c == '"') {
            if (!key) return finish();
            prefix += '"';
            JsonParser parser{prefix.data(), prefix.data() + prefix.size()};
            std::string name;
            if (!parser.parse_string(name)) return false;
            auto &f = stack.back();
            auto &keys = f.schema->keys;
            auto it = std::ranges::find(keys, name);
            expected = &any;
            if (it != keys.end()) {
                size_t i = it - keys.begin();
                if (f.used[i] ||
                    (f.schema->ordered && std::ranges::find(f.used, false) != f.used.begin() + i))
                    return false;
                f.used[i] = true;
                expected = &f.schema->children[i];
            } else if (f.schema->closed)
                return false;
            prefix.clear();
            phase = Colon;
            return true;
        } else if (c >= 128) {
            if (c < 194 || c > 244) return false;
            utf = c < 224 ? 1 : c < 240 ? 2 : 3;
            if (c == 224) min_byte = 160;
            if (c == 237) max_byte = 159;
            if (c == 240) min_byte = 144;
            if (c == 244) max_byte = 143;
        }
        if (!key) return true;
        prefix += char(c);
        auto &f = stack.back();
        if (!f.schema->closed) return true;
        // Closed objects generate canonical JSON spellings of property names.
        for (size_t i = 0; i < f.used.size(); ++i) {
            if (f.used[i]) continue;
            if (f.schema->quoted_keys[i].starts_with(prefix)) return true;
            if (f.schema->ordered) break;
        }
        return false;
    }

    bool literal_byte(char c) {
        prefix += c;
        bool exact = false, more = false;
        auto probe = [&](std::string_view s) {
            if (s == prefix)
                exact = true;
            else if (s.starts_with(prefix))
                more = true;
        };
        if (!expected->literals.empty()) {
            for (auto &s : expected->literals)
                probe(s);
        } else {
            if (expected->type != "null") {
                probe("true");
                probe("false");
            }
            if (expected->type != "boolean") probe("null");
        }
        if (more) return true;
        if (exact) return finish();
        prefix.pop_back();
        // A numeric enum member can be a prefix of a longer member.
        return std::ranges::find(expected->literals, prefix) != expected->literals.end() && finish() &&
               step(c);
    }

    bool step(unsigned char c) {
        if (phase == String) return string_byte(c);
        if (phase == Literal) return literal_byte(c);
        const bool digit = c >= '0' && c <= '9';
        if (phase >= Minus) {
            if (digit) {
                if (phase == Zero) return false;
                if (phase == Minus)
                    phase = c == '0' ? Zero : Digits;
                else if (phase == Dot)
                    phase = Fraction;
                else if (phase == Exp || phase == Sign)
                    phase = Exponent;
                return true;
            }
            if (phase == Exp && (c == '+' || c == '-')) {
                phase = Sign;
                return true;
            }
            if (phase == Minus || phase == Dot || phase == Exp || phase == Sign) return false;
            if (expected->type != "integer") {
                if (c == '.' && (phase == Zero || phase == Digits)) {
                    phase = Dot;
                    return true;
                }
                if ((c == 'e' || c == 'E') && phase != Exponent) {
                    phase = Exp;
                    return true;
                }
            }
            finish();
        }
        if (c == ' ' || c == '\r' || c == '\t' || c == '\n') return true;
        if (phase == Done) return false;
        if (phase == After) {
            auto &f = stack.back();
            if (c == (f.object ? '}' : ']')) return f.complete() && close();
            if (c != ',' || !f.remaining()) return false;
            phase = f.object ? Key : Value;
            if (!f.object) expected = f.schema == &any ? &any : &f.schema->children.front();
            return true;
        }
        if (phase == FirstKey || phase == Key) {
            auto &f = stack.back();
            if (phase == FirstKey && c == '}') return f.complete() && close();
            if (c != '"' || !f.remaining()) return false;
            phase = String;
            key = true;
            prefix = "\"";
            return true;
        }
        if (phase == Colon) {
            phase = Value;
            return c == ':';
        }
        if (phase == FirstItem && c == ']') return close();
        auto &t = expected->type;
        if (!expected->literals.empty() ||
            ((t == "any" || t == "null" || t == "boolean") && (c == 'n' || c == 't' || c == 'f'))) {
            phase = Literal;
            return literal_byte(c);
        }
        if (c == '{' || c == '[') {
            if (stack.size() >= 128 || (t != "any" && t != (c == '{' ? "object" : "array"))) return false;
            stack.push_back({expected, c == '{', std::vector<bool>(expected->keys.size())});
            phase = c == '{' ? FirstKey : FirstItem;
            if (c == '[' && expected != &any) expected = &expected->children.front();
            return true;
        }
        if (c == '"' && (t == "any" || t == "string")) {
            phase = String;
            key = false;
            return true;
        }
        if ((digit || c == '-') && (t == "any" || t == "integer" || t == "number")) {
            phase = c == '-' ? Minus : c == '0' ? Zero : Digits;
            return true;
        }
        return false;
    }

  public:
    explicit State(const Schema &root) : expected(&root) {}
    bool complete() const { return phase == Done; }
    bool feed(std::string_view piece) {
        for (unsigned char c : piece)
            if (!step(c)) return false;
        return !piece.empty();
    }
};

class Grammar final : public TokenMask {
    Schema root;
    State state;
    std::vector<std::string> pieces;
    int32_t eos = -1;

  public:
    Grammar() : state(root) {}
    Grammar(const Grammar &) = delete;
    Grammar &operator=(const Grammar &) = delete;

    bool init(const JsonVal &format) {
        auto type = format.get("type");
        if (!type || type->type != JsonVal::String) return false;
        if (type->sval == "json_object") {
            root.type = "object";
            return fields(format, {"type"});
        }
        auto spec = format.get("json_schema");
        if (type->sval != "json_schema" || !fields(format, {"type", "json_schema"}) || !spec ||
            !fields(*spec, {"name", "description", "schema", "strict"}))
            return false;
        auto name = spec->get("name"), schema = spec->get("schema"), strict = spec->get("strict");
        if (auto d = spec->get("description"); d && d->type != JsonVal::String) return false;
        if (!name || name->type != JsonVal::String || name->sval.empty() || name->sval.size() > 64 ||
            (strict && strict->type != JsonVal::Bool))
            return false;
        for (unsigned char c : name->sval)
            if (!(c >= 'a' && c <= 'z') && !(c >= 'A' && c <= 'Z') && !(c >= '0' && c <= '9') && c != '_' &&
                c != '-')
                return false;
        return schema && root.compile(*schema, strict && strict->bval) && root.type == "object";
    }
    template <class Decode> void bind(size_t count, int32_t end, Decode decode) {
        eos = end;
        pieces.resize(count);
        for (size_t i = 0; i < count; ++i)
            pieces[i] = decode(int32_t(i));
    }
    bool allows(std::string_view piece) const { return State(state).feed(piece); }
    bool complete() const { return state.complete(); }
    bool accept(int32_t id) override {
        if (id == eos) return complete();
        State next = state;
        if (size_t(id) >= pieces.size() || !next.feed(pieces[id])) return false;
        state = std::move(next);
        return true;
    }
    void apply(std::span<float> logits) const override {
        // Most of the vocabulary shares an impossible first byte at a
        // structural boundary. Probe that byte once per row.
        std::array<bool, 256> first{};
        State trial = state;
        for (size_t b = 0; b < first.size(); ++b) {
            trial = state;
            const char c = char(b);
            first[b] = trial.feed({&c, 1});
        }
        for (size_t i = 0; i < logits.size(); ++i) {
            if (int32_t(i) == eos) {
                if (!complete()) logits[i] = -INFINITY;
                continue;
            }
            if (i < pieces.size() && !pieces[i].empty() && first[uint8_t(pieces[i][0])]) {
                if (pieces[i].size() == 1) continue;
                trial = state;
                if (trial.feed(pieces[i])) continue;
            }
            logits[i] = -INFINITY;
        }
    }
};

inline bool parse(const JsonVal &request, std::unique_ptr<Grammar> &out, std::string &error,
                  std::string_view body = {}) {
    out.reset();
    auto format = request.get("response_format");
    if (!format) return true;
    // The legacy request DOM normalizes some invalid escapes and numbers.
    // Check the wire representation before compiling a structured request.
    if (!body.empty()) {
        Schema object;
        object.type = "object";
        State reader(object);
        if (!reader.feed(body) || !reader.complete()) {
            error = "invalid JSON in response_format request";
            return false;
        }
    }
    auto type = format->get("type");
    if (std::ranges::count(request.obj_keys, "response_format") == 1) {
        if (type && type->type == JsonVal::String && type->sval == "text" && fields(*format, {"type"}))
            return true;
        auto g = std::make_unique<Grammar>();
        if (g->init(*format)) {
            auto tools = request.get("tools"), stop = request.get("stop");
            if ((tools && tools->type != JsonVal::Null &&
                 (tools->type != JsonVal::Array || !tools->arr.empty())) ||
                (stop && stop->type != JsonVal::Null)) {
                error = "structured response_format cannot be combined with tools or stop";
                return false;
            }
            out = std::move(g);
            return true;
        }
    }
    error = "invalid or unsupported response_format or JSON schema";
    return false;
}
} // namespace uka::structured
