#include "uka/suffix_tree.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace {
using Tokens = std::vector<int32_t>;
using Clock = std::chrono::steady_clock;

void check(bool ok, const char* description) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", description);
        std::exit(1);
    }
}

void repetition(std::string_view line) {
    Tokens history;
    for (int i = 0; i < 6; ++i) history.insert(history.end(), line.begin(), line.end());
    uka::SuffixDrafter drafter;
    for (auto token : history) drafter.append_tokens(&token, 1);
    Tokens query{-1};
    query.insert(query.end(), line.begin(), line.begin() + 9);
    auto draft = drafter.speculate(query.data(), query.size());
    check(draft.match_len == 9, "longest matching suffix");
    check(draft.tokens == Tokens(line.begin() + 9, line.begin() + 17), "exact continuation");
    check(draft.expected_accept == 8, "deterministic expected length");
}

void acceptance() {
    uka::SuffixDrafter d;
    Tokens history{1, 2, 9, 1, 2, 8, 1, 3, 1};
    d.append_tokens(history.data(), history.size());
    int32_t recent = 1;
    auto query = [&] { return d.speculate(&recent, 1, 2); };
    auto first = query();
    check(first.tokens == Tokens{2, 8}, "frequency and token-ID tie break");
    check(std::abs(first.expected_accept - 1.f) < 1e-5, "cumulative prefix confidence");
    check(d.speculate(&recent, 1, 2, .7f).tokens.empty(), "minimum probability");
    check(query().tokens == first.tokens, "discarding a draft preserves history");
    int32_t accepted = 3;
    d.append_tokens(&accepted, 1);
    check(std::abs(d.speculate(&recent, 1, 1).expected_accept - .5f) < 1e-5,
          "append updates cross-batch continuation");
    d.reset();
    check(query().match_len == 0 && query().tokens.empty(), "reset clears history");
    d.append_tokens(history.data(), history.size());
    check(query().tokens == first.tokens, "reset and replay");
    check(d.speculate(nullptr, 0).tokens.empty(), "empty query");
}

void benchmark() {
    constexpr std::size_t count = 128 * 1024;
    constexpr int trials = 20000;
    Tokens history(count);
    for (std::size_t i = 0; i < count; ++i) {
        // Repeated records interleaved with varying numeric fields.
        history[i] = i % 24 == 0 ? 100 + (i / 24) % 257 : i % 24;
    }
    uka::SuffixDrafter d;
    const auto begin = Clock::now();
    d.append_tokens(history.data(), count);
    const auto built = Clock::now();
    std::size_t drafted = 0;
    for (int i = 0; i < trials; ++i) {
        auto offset = (static_cast<std::size_t>(i) * 7919) % (count - 40);
        auto draft = d.speculate(history.data() + offset, 32);
        drafted += draft.tokens.size();
        check(draft.match_len == 32, "depth-bound match");
    }
    const auto end = Clock::now();
    using Micros = std::chrono::duration<double, std::micro>;
    double append = Micros(built - begin).count();
    double speculate = Micros(end - built).count() / trials;
    std::printf("128K tokens: append %.1f us total (%.3f us/token), speculate %.3f us/call "
                "(%d queries, %.2f drafted tokens/call)\n",
                append, append / count, speculate, trials, double(drafted) / trials);
    check(speculate < 10, "mean speculate latency below 10 us");
}
} // namespace

int main() {
    repetition("while (ready) { consume(item); }\n");
    repetition(R"({"status":"ready","value":42})");
    repetition("Every morning the train crosses the river. ");
    acceptance();
    benchmark();
    std::puts("All suffix drafter tests passed.");
}
