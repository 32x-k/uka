#include "uka/sampling_options.hpp"
#include "uka/spec_sampling.hpp"
#include <array>
#include <cstdio>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (false)

int main() {
    using namespace uka::sampling;
    uka::SamplingParams p;
    CHECK(p.valid() && p.plain_argmax() && p.legacy_greedy());
    std::mt19937_64 rng(42);
    std::vector<float> logits(1024);
    for (int i = 0; i < 256; ++i) {
        for (auto& v : logits) v = float(int(rng() % 100) - 50);
        CHECK(sample(logits, {}, p, rng()) == std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    p.temperature = 1;
    p.top_p = 1;
    p.top_k = 0;
    CHECK(!p.plain_argmax() && !p.legacy_greedy());
    std::fill(logits.begin(), logits.end(), 0);
    CHECK(distribution(logits, {}, p).size() == 1024);
    CHECK(sample(logits, {}, p, UINT64_MAX) == 1023);
    uka::spec::Dist target;
    uka::spec::target_dist(logits.data(), int(logits.size()), 1, 0, 1, target);
    CHECK(target.toks.size() == 1024 && target.toks.back() == 1023);
    p.top_p = .5f;
    CHECK(sample(logits, {}, p, UINT64_MAX) == 511);
    p.top_k = 7;
    CHECK(sample(logits, {}, p, UINT64_MAX) == 3);
    // The last two high scores must displace the largest IDs among
    // equal candidates, including when the initial prefix contains holes.
    p.top_p = 1;
    p.top_k = 3;
    logits = {NAN, 1, -INFINITY, 1, 1, 2, 1, 2, 1};
    auto top = distribution(logits, {}, p);
    CHECK(top.size() == 3 && top[0].id == 5 && top[1].id == 7 && top[2].id == 1);
    CHECK(top[0].value == top[1].value);
    p.repetition_penalty = 4;
    top = distribution(logits, std::array<int32_t, 2>{5, 7}, p);
    CHECK(top.size() == 3 && top[0].id == 1 && top[1].id == 3 && top[2].id == 4);
    p.repetition_penalty = 1;
    p.top_k = 0;
    p.top_p = 1;
    p.temperature = 2;
    logits = {2, 0, -2};
    auto d = distribution(logits, {}, p);
    CHECK(d.size() == 3 && std::abs(d[0].value - 1 / (1 + std::exp(-1.) + std::exp(-2.))) < 1e-12);
    p.min_p = .3f;
    d = distribution(logits, {}, p);
    CHECK(d.size() == 2 && d[1].id == 1 && std::abs(d[1].value - 1 / (1 + std::exp(1.))) < 1e-12);
    p.top_p = .72f;
    CHECK(distribution(logits, {}, p).size() == 1);
    p = {};
    const std::array<int32_t, 2> twice{0, 0};
    logits = {3, 2};
    p.presence_penalty = .75f;
    CHECK(!p.legacy_greedy() && sample(logits, twice, p, 0) == 0);
    p.presence_penalty = 1.5f;
    CHECK(sample(logits, twice, p, 0) == 1);
    p.presence_penalty = 0;
    p.frequency_penalty = .75f;
    CHECK(sample(logits, twice, p, 0) == 1);
    p.frequency_penalty = 0;
    p.repetition_penalty = 2;
    CHECK(p.legacy_greedy() && !p.plain_argmax());
    CHECK(sample(logits, twice, p, 0) == 1);
    logits = {6, 2};
    CHECK(sample(logits, twice, p, 0) == 1); // legacy greedy applies 6/2/2
    logits = {-2, -3};
    CHECK(sample(logits, twice, p, 0) == 1);
    std::vector<int32_t> history(129, 1);
    history[0] = 0;
    CHECK(sample(logits, history, p, 0) == 0);
    p.temperature = .8f;
    p.presence_penalty = -.25f;
    p.frequency_penalty = .5f;
    p.top_p = 1;
    d = distribution(logits, twice, p);
    CHECK(d.size() == 2 && d[0].id == 1);
    CHECK(std::abs(d[0].value - 1 / (1 + std::exp(-1.75 / p.temperature))) < 1e-12);
    logits = {NAN, -INFINITY, 1, INFINITY, INFINITY};
    d = distribution(logits, {}, p);
    CHECK(d.size() == 2 && d[0].id == 3 && d[1].id == 4 && d[0].value == .5);
    logits = {NAN, -INFINITY};
    CHECK(sample(logits, {}, p, 0) == -1 && sample({}, {}, p, 0) == -1);
    logits.assign(64, 0);
    p.seed = 1234;
    Sampler a, b, c;
    a.reset(p, twice);
    b.reset(p, twice);
    ++p.seed;
    c.reset(p, twice);
    bool different = false;
    for (int i = 0; i < 64; ++i) {
        int id = a.next(logits);
        CHECK(id >= 0 && id == b.next(logits));
        different |= id != c.next(logits);
    }
    CHECK(different && a.position() == 66);
    // Missing rows are strictly below top-k, including the ID holes
    // between equal logits at the cutoff. The RNG must advance once.
    {
        Sampler dense, compact;
        const std::array<int32_t, 5> kept{1, 3, 5, 6, 7};
        const std::array<float, 5> scores{2, 1, 0, 0, 0};
        const std::array<float, 8> full{-1, 2, -1, 1, -2, 0, 0, 0};
        p = {.temperature = .8f, .top_p = .95f, .top_k = 4, .min_p = .01f, .seed = 43};
        dense.reset(p, twice);
        compact.reset(p, twice);
        CHECK(compact.unmasked_top_k() == 4);
        CHECK(compact.next_top_k({}, {}) == -1);
        CHECK(compact.next_top_k(scores, std::span(kept).first(4)) == -1);
        CHECK(compact.next_top_k(scores, std::array<int32_t, 5>{1, 3, 5, 6, 6}) == -1);
        CHECK(compact.next_top_k(scores, std::array<int32_t, 5>{1, 3, 5, 7, 6}) == -1);
        for (int i = 0; i < 256; ++i)
            CHECK(dense.next(full) == compact.next_top_k(scores, kept));
        CHECK(compact.position() == 258);
        p.presence_penalty = .1f;
        compact.reset(p, twice);
        CHECK(!compact.unmasked_top_k() && compact.next_top_k(scores, kept) == -1);
        CHECK(compact.position() == twice.size());
        struct Mask : uka::TokenMask {
            void apply(std::span<float>) const override {}
            bool accept(int32_t) override { return true; }
        } mask;
        for (uka::SamplingParams other : {
                 uka::SamplingParams{.temperature = .8f, .top_k = 0},
                 uka::SamplingParams{.temperature = .8f, .frequency_penalty = .2f},
                 uka::SamplingParams{.temperature = .8f, .repetition_penalty = 1.1f},
                 uka::SamplingParams{.temperature = .8f, .grammar = &mask},
                 uka::SamplingParams{}}) {
            other.seed = 43;
            compact.reset(other, twice);
            CHECK(!compact.unmasked_top_k() && compact.next_top_k(scores, kept) == -1);
        }
    }
    // The cutoff excludes all history entries. Changing either their
    // sign or multiplicity must give the same dense row and RNG sequence.
    for (int test = 0; test < 6; ++test) {
        p = {.temperature = test < 2 ? 0.f : .88f, .top_p = .91f, .top_k = 7,
             .min_p = .01f, .presence_penalty = test == 1 ? -.65f : 0.f,
             .frequency_penalty = test > 1 ? (test & 1 ? .1f : -.1f) : 0.f,
             .repetition_penalty = test % 3 ? .85f : 1.2f, .seed = 43};
        std::vector<int32_t> history(136, 16);
        history[0] = 4;
        history[10] = -1;
        history[11] = 512;
        history[12] = 222;
        Sampler dense, compact;
        dense.reset(p, history);
        compact.reset(p, history);
        const int k = compact.candidate_top_k();
        CHECK(k == (test < 2 ? 1 : p.top_k));
        CHECK(compact.penalty_window().size() == window);
        std::array<float, 256> full{};
        std::array<int32_t, 7> missing{2, 7, 16, 23, 24, 25, 254};
        CHECK(compact.next_top_k(std::array<float, 7>{}, missing, 256) == -1);
        CHECK(compact.position() == history.size());
        for (int i = 0; i < 256; ++i) {
            std::array<bool, 256> keep{};
            for (int j : std::span(history).last(window))
                if (unsigned(j) < keep.size()) keep[j] = true;
            std::vector<float> unadjusted;
            for (size_t j = 0; j < full.size(); ++j) {
                full[j] = float(int(rng() % 33) - 16) * .25f;
                if (!keep[j]) unadjusted.push_back(full[j]);
            }
            std::sort(unadjusted.begin(), unadjusted.end(), std::greater<>());
            std::vector<float> scores;
            std::vector<int32_t> ids;
            for (int j = 0; j < int(full.size()); ++j)
                if (keep[j] || full[j] >= unadjusted[k - 1]) {
                    ids.push_back(j);
                    scores.push_back(full[j]);
                }
            const int id = dense.next(full);
            CHECK(id >= 0 && id == compact.next_top_k(scores, ids, int(full.size())));
            history.push_back(id);
        }
    }
    for (auto [name, text] : std::initializer_list<std::pair<const char*, const char*>>{
             {"--temp","nan"}, {"--temp","-1"}, {"--top-p","0"}, {"--top-k","-1"},
             {"--top-k","2.3"}, {"--min-p","1.1"}, {"--frequency-penalty","inf"},
             {"--presence-penalty","-3"}, {"--repetition-penalty","0"}, {"--seed","-1"}}) {
        p = {};
        CHECK(option(name) && !set_option(p, name, text));
    }
    p = {};
    std::ofstream("config.json") << R"({"temperature":0.6,"top_k":0,"top_p":0.93,"min_p":0.1,"do_sample":true})";
    CHECK(set_option(p, "--sampling-config", "config.json"));
    CHECK(p.temperature == .6f && p.top_k == 0 && p.top_p == .93f && p.min_p == .1f);
    std::ofstream("config.json") << R"({"top_k":1.5})";
    CHECK(!set_option(p, "--sampling-config", "config.json"));
    std::remove("config.json");
    return 0;
}
