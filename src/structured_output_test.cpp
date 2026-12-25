#include "uka/structured_output.hpp"
#include <array>
#include <cstdio>

#define CHECK(expr)                                                                                          \
    do {                                                                                                     \
        if (!(expr)) {                                                                                       \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr);                                          \
            return 1;                                                                                        \
        }                                                                                                    \
    } while (false)

using namespace uka;

static bool parse(std::string text, std::unique_ptr<structured::Grammar> &g) {
    JsonVal root;
    JsonParser parser{text.data(), text.data() + text.size()};
    std::string error;
    return parser.parse_value(root) && parser.p == parser.end && structured::parse(root, g, error, text);
}

int main() {
    std::unique_ptr<structured::Grammar> g;
    SamplingParams p;
    sampling::Sampler sampler;
    for (auto text : {"{}", R"({"response_format":{"type":"text"}})"}) {
        CHECK(parse(text, g) && !g);
        p.grammar = g.get();
        sampler.reset(p, std::array<int32_t, 2>{1, 2});
        CHECK(!sampler.active() && !sampler.position() && p.legacy_greedy());
    }
    CHECK(!parse(R"({"response_format":{"type":"te\xt"}})", g));
    CHECK(!parse(R"({"response_format":{"type":"json_object"},"stop":"x"})", g));
    CHECK(!parse(R"({"response_format":{"type":"json_object"},"tools":[{}]})", g));
    CHECK(parse(R"({"response_format":{"type":"json_object"}})", g) && g);
    for (auto good : {R"({})", R"({"a":[{},[],false,null,-0.12e+4,"\uD83D\uDE00"]})",
                      R"( {"s":"日本語","x":{"y":1}} )", R"({"x":"\uD8)"})
        CHECK(g->allows(good));
    for (auto bad : {"", "[]", "{}x", "{,", "{\"x\":1,}", R"({"x":[true,]})", R"({"x":01})", R"({"x":-})",
                     R"({"x":1.e2})", R"({"x":0e-})", R"({"x":"\z)", R"({"x":"\udfff)", R"({"x":"\ud800x)",
                     "{\"x\":\"\xF4\x90", "{\"x\":\"\xED\xA0"})
        CHECK(!g->allows(bad));
    std::vector<std::string> split = {"{\"x\":\"\xE3", "\x81", "\x82\"}", "bad", ""};
    g->bind(split.size(), 4, [&](int i) { return split[i]; });
    auto masked = std::array<float,5>{0, 1, 2, 3, 4};
    g->apply(masked);
    CHECK(masked[0] == 0 && masked[1] == -INFINITY && masked[2] == -INFINITY &&
          masked[3] == -INFINITY && masked[4] == -INFINITY);
    CHECK(!g->accept(4) && g->accept(0) && !g->accept(3) && g->accept(1) && g->accept(2) && g->accept(4));

    const std::string start =
        R"({"response_format":{"type":"json_schema","json_schema":{"name":"test","strict":true,"schema":)";
    CHECK(parse(start + R"({"type":"object","additionalProperties":false,"required":["a","b","c","d","e"],
        "properties":{"a":{"type":"array","items":{"type":"object","properties":{"k":{"type":"string","enum":["red","rose"]}},
        "required":["k"],"additionalProperties":false}},"b":{"type":"number"},"c":{"type":"integer","enum":[1,12]},
        "d":{"type":"boolean"},"e":{"type":"null"}}}}}})",
                g));
    for (auto bad : {"{}", R"({"b")", R"({"a":[{"x)", R"({"a":[{}])", R"({"a":[{"k":"ra)",
                     R"({"a":[],"b":true)", R"({"a":[],"b":1,"c":1.)", R"({"a":[],"b":1,"c":13)",
                     R"({"a":[],"b":1,"c":1,"d":null)", R"({"a":[],"b":1,"c":1,"d":true,"e":null,)"})
        CHECK(!g->allows(bad));
    std::vector<std::string> tokens = {R"({"a":[{"k":"r)",
                                       R"(ose"}],"b":-1.2e)",
                                       R"(+3,"c":1)",
                                       R"(2,"d":fal)",
                                       R"(se,"e":null})",
                                       "INVALID",
                                       ""};
    g->bind(tokens.size(), 6, [&](int i) { return tokens[i]; });
    p.grammar = g.get();
    CHECK(!p.plain_argmax() && !p.legacy_greedy());
    p.top_k = 1;
    p.temperature = 0.8f;
    sampler.reset(p, {});
    std::array<float, 7> logits{1, 1, 1, 1, 1, 100, 200};
    CHECK(sampler.active());
    for (int id : {0, 1, 2, 3, 4, 6}) {
        CHECK(g->complete() == (id == 6));
        CHECK(sampling::sample(logits, {}, p, 0) == id);
        CHECK(sampler.next(logits) == id);
    }
    CHECK(logits[5] == 100 && logits[6] == 200);
    CHECK(parse(R"({"response_format":{"type":"json_schema","json_schema":{"name":"test","strict":false,
        "schema":{"type":"object","properties":{"n":{"type":"integer"}},"additionalProperties":false}}}})",
                g));
    CHECK(g->allows("{}") && g->allows(R"({"n":-42})") && !g->allows(R"({"n":1.)") && !g->allows(R"({"x)") &&
          !g->allows(R"({"n":1,)"));
    p.grammar = g.get();
    p.temperature = 0;
    CHECK(sampling::sample(logits, {}, p, 0) == -1);
    const std::array<std::string_view, 5> greedy = {"{", R"("n":-4})", R"("n":true})", "}", ""};
    g->bind(greedy.size(), 4, [&](int i) { return greedy[i]; });
    sampler.reset(p, {});
    const std::array<float,5> scores{0, 10, 100, 2, 1000};
    CHECK(sampler.active() && sampler.next(scores) == 0 && sampler.next(scores) == 1 &&
          sampler.next(scores) == 4);
    sampler.reset({}, {});
    CHECK(!sampler.active() && sampler.position() == 0);
    for (
        auto bad :
        {R"({"type":"object"})", R"({"type":"array","items":{"type":"null"}})",
         R"({"type":"object","properties":{},"additionalProperties":false,"required":["a"]})",
         R"({"type":"object","properties":{"x":{"type":"array"}},"additionalProperties":false,"required":["x"]})",
         R"({"type":"object","properties":{"x":{"type":"string","enum":[1]}},"additionalProperties":false,"required":["x"]})",
         R"({"type":"object","properties":{},"additionalProperties":false,"oneOf":[]})"})
        CHECK(!parse(start + bad + "}}}", g));
    return 0;
}
