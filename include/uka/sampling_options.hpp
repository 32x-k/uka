#pragma once
#include "uka/common_sampling.hpp"
#include "uka/server_json.hpp"
#include <charconv>
#include <fstream>
#include <iterator>
#include <string_view>

namespace uka::sampling {
inline bool read_json(const JsonVal& root, SamplingParams& p) {
    if (root.type != JsonVal::Object) return false;
    auto number = [&](const char* name, float& field) {
        const auto* v = root.get_non_null(name);
        if (!v) return true;
        if (v->type != JsonVal::Number || !std::isfinite(v->nval)) return false;
        field = float(v->nval);
        return true;
    };
    if (!number("temperature", p.temperature) || !number("top_p", p.top_p) ||
        !number("min_p", p.min_p) || !number("presence_penalty", p.presence_penalty) ||
        !number("frequency_penalty", p.frequency_penalty) ||
        !number("repeat_penalty", p.repetition_penalty) ||
        !number("repetition_penalty", p.repetition_penalty) ||
        !number("draft_temperature", p.draft_temperature)) return false;
    if (auto* v = root.get_non_null("top_k")) {
        if (v->type != JsonVal::Number || !(v->nval >= 0 && v->nval <= INT32_MAX) ||
            v->nval != std::trunc(v->nval)) return false;
        p.top_k = int(v->nval);
    }
    if (auto* v = root.get_non_null("seed")) {
        // JsonVal stores numbers as doubles. Reject inexact integer requests.
        if (v->type != JsonVal::Number || !(v->nval >= 0 && v->nval < 0x1p53) ||
            v->nval != std::trunc(v->nval)) return false;
        p.seed = uint64_t(v->nval);
    }
    return p.valid();
}

inline bool option(std::string_view name) {
    return name == "--temperature" || name == "--temp" || name == "--top-p" ||
           name == "--top-k" || name == "--min-p" || name == "--presence-penalty" ||
           name == "--frequency-penalty" || name == "--repetition-penalty" ||
           name == "--repeat-penalty" || name == "--seed" || name == "--sampling-config";
}

inline bool set_option(SamplingParams& p, std::string_view name, std::string_view text) {
    auto parse = [&](auto& field) {
        const char* end = text.data() + text.size();
        auto result = std::from_chars(text.data(), end, field);
        return result.ec == std::errc{} && result.ptr == end && p.valid();
    };
    if (name == "--sampling-config") {
        std::ifstream file{std::string(text)};
        if (!file) return false;
        std::string data(std::istreambuf_iterator<char>{file}, {});
        JsonParser parser{data.data(), data.data() + data.size()};
        JsonVal root;
        if (!parser.parse_value(root)) return false;
        parser.skip_ws();
        if (parser.p != parser.end || !read_json(root, p)) return false;
        if (auto* flag = root.get("do_sample")) {
            if (flag->type != JsonVal::Bool) return false;
            if (!flag->bval) p.temperature = 0;
            else if (!root.get("temperature")) p.temperature = 1;
        }
        return true;
    }
    if (name == "--temp" || name == "--temperature") return parse(p.temperature);
    if (name == "--top-p") return parse(p.top_p);
    if (name == "--top-k") return parse(p.top_k);
    if (name == "--min-p") return parse(p.min_p);
    if (name == "--presence-penalty") return parse(p.presence_penalty);
    if (name == "--frequency-penalty") return parse(p.frequency_penalty);
    if (name == "--repeat-penalty" || name == "--repetition-penalty") return parse(p.repetition_penalty);
    if (name == "--seed") return parse(p.seed);
    return false;
}
} // namespace uka::sampling
