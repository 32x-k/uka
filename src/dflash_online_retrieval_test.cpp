#include "uka/dflash_online_retrieval.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string_view>

namespace {

constexpr int kGuard = 2048;
constexpr int kRows = 512;

const std::vector<uint8_t> kWordPieces = [] {
    std::vector<uint8_t> pieces(140000, 1);
    for (int id = 0; id < 256; ++id) {
        const char byte = static_cast<char>(id);
        pieces[id] = uka::DflashOnlineRetrieval::word_piece(std::string_view(&byte, 1));
    }
    return pieces;
}();

void require(bool condition, const char* message) {
    if (condition) return;
    std::fprintf(stderr, "FAIL: %s\n", message);
    std::exit(1);
}

std::vector<int32_t> distinct_tokens(int size) {
    std::vector<int32_t> tokens(size);
    std::iota(tokens.begin(), tokens.end(), 1000);
    return tokens;
}

// Byte IDs make these fixtures independent of model files and tokenizer setup.
void write_text(std::vector<int32_t>& tokens, int start, std::string_view text) {
    for (unsigned char byte : text) tokens[start++] = byte;
}

void test_committed_boundary(bool hierarchical) {
    constexpr int pos = 8192;
    auto tokens = distinct_tokens(pos + 128);
    write_text(tokens, pos - 64, "instrument maintenance dispatch");
    write_text(tokens, pos, "instrument maintenance dispatch");
    write_text(tokens, pos - kGuard, "instrument maintenance dispatch");
    write_text(tokens, pos - kGuard - 2, "dispatch"); // crosses the exclusive guard boundary
    uka::DflashOnlineRetrieval search;
    require(search.select(tokens, pos, kGuard, kRows, kWordPieces, hierarchical).start == -1,
            "future and guarded occurrences cannot turn on retrieval");

    auto prefix = distinct_tokens(pos + 128);
    write_text(prefix, 256, "instrument maintenance dispatch");
    write_text(prefix, pos - 64, "instrument maintenance dispatch");
    uka::DflashOnlineRetrieval baseline;
    const auto expected = baseline.select(prefix, pos, kGuard, kRows, kWordPieces, hierarchical);
    uka::DflashOnlineRetrieval with_future;
    std::fill(prefix.begin() + pos, prefix.end(), 0);
    write_text(prefix, pos, "unrelated upcoming draft about something entirely different");
    const auto actual = with_future.select(prefix, pos, kGuard, kRows, kWordPieces, hierarchical);
    require(expected.start == actual.start && expected.score == actual.score,
            "future token changes leave both selection and score unchanged");

    auto edge = distinct_tokens(pos);
    write_text(edge, pos - kGuard - 6, "xyzabc");
    write_text(edge, pos - 16, "xyzabc");
    uka::DflashOnlineRetrieval exact_boundary;
    require(exact_boundary.select(edge, pos, kGuard, kRows, kWordPieces, hierarchical).start == pos - kGuard - kRows,
            "the last legal window may end exactly at the exclusive guard boundary");
    require(exact_boundary.select(edge, pos - 1, kGuard, kRows, kWordPieces, hierarchical).start == -1,
            "an earlier frontier cannot reuse a later match");
}

void test_recall(bool hierarchical) {
    const std::pair<std::string_view, std::string_view> cases[] = {
        {"API contract: rebuild_context(cache, PreservePositions); save the mapping.",
         "Write the caller for rebuild_context(cache, PreservePositions)."},
        {"Archive reconciliation sheet from Kestrel Ridge. Registry 78B.",
         "Use the archive reconciliation sheet to identify the registry."},
        {"運用監視メモ。復旧手順と監査証跡を保存する。責任者は青木。",
         "運用監視メモを参照して、復旧手順と監査証跡を説明して。"},
    };
    constexpr int pos = 32768;
    constexpr int record = 6001;
    for (const auto& [history, query] : cases) {
        auto tokens = distinct_tokens(pos);
        write_text(tokens, record, history);
        write_text(tokens, pos - 100, query);
        uka::DflashOnlineRetrieval search;
        const int start = search.select(tokens, pos, kGuard, kRows, kWordPieces, hierarchical).start;
        require(start >= 0 && start <= record && start + kRows >= record + static_cast<int>(history.size()),
                "retrieves the complete earlier code, archive or JP operations record");
    }
}

void test_gate_and_refresh(bool hierarchical) {
    constexpr int pos = 16384;
    auto tokens = distinct_tokens(pos + 256);
    uka::DflashOnlineRetrieval search;
    require(search.select(tokens, kGuard, kGuard, kRows, kWordPieces, hierarchical).start == -1, "short prompt uses stock");
    require(search.select(tokens, pos, kGuard, kRows, kWordPieces, hierarchical).start == -1, "distinct history uses stock");

    std::mt19937 random(97);
    for (int32_t& token : tokens) token = 1000 + static_cast<int32_t>(random() % 64000);
    search = {};
    require(search.select(tokens, pos, kGuard, kRows, kWordPieces, hierarchical).start == -1, "random history uses stock");

    std::fill(tokens.begin(), tokens.end(), 7);
    search = {};
    require(search.select(tokens, pos, kGuard, kRows, kWordPieces, hierarchical).start == -1, "ubiquitous n-grams use stock");

    tokens = distinct_tokens(pos + 256);
    write_text(tokens, 256, "alpha");
    write_text(tokens, 4096, "alpha");
    write_text(tokens, pos - 8, "alpha");
    search = {};
    const auto first = search.select(tokens, pos, kGuard, kRows, kWordPieces, hierarchical);
    require(first.start == 128, "equal scores select the earlier window");
    write_text(tokens, pos, "factory tooling");
    // Install the challenger before creating an index that can see it.
    write_text(tokens, 4110, "factory tooling");
    search = {};
    require(search.select(tokens, pos, kGuard, kRows, kWordPieces, hierarchical).start == first.start, "committed frontier excludes challenger query");
    require(search.select(tokens, pos + 15, kGuard, kRows, kWordPieces, hierarchical).start == first.start, "refresh interval retains incumbent");
    uka::DflashOnlineRetrieval gated;
    require(gated.select(tokens, pos, kGuard, 256, kWordPieces, hierarchical, 12).start >= 0,
            "256-row gate sees committed match");
    require(gated.select(tokens, pos + 15, kGuard, 256, kWordPieces, hierarchical, 12).start >= 4096 - 256,
            "gate bypasses the refresh interval");
    uka::DflashOnlineRetrieval strict;
    require(strict.select(tokens, pos, kGuard, kRows, kWordPieces, hierarchical, first.score + 1).start < 0,
            "weak match blocked before draft");
    require(search.select(tokens, pos + 16, kGuard, kRows, kWordPieces, hierarchical).start >= 4096 - kRows,
            "a stronger match switches to the challenger after refresh");
    require(search.select(tokens, pos + 256, kGuard, kRows, kWordPieces, hierarchical).start == -1, "lost confidence returns stock");
}

void test_latency(int size, bool matched, bool hierarchical) {
    constexpr int steps = 1024;
    auto tokens = distinct_tokens(size + steps * 4);
    if (matched) {
        for (int j = 0; j < 8; ++j) {
            std::copy_n(tokens.begin() + size - 128, 128 + steps, tokens.begin() + j * 2048);
        }
    }
    uka::DflashOnlineRetrieval search;
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    search.index_committed(tokens, size, kGuard);
    const double index_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    std::vector<double> timings;
    for (int step = 0; step < steps; ++step) {
        const auto before = Clock::now();
        const auto match = search.select(tokens, size + step, kGuard, kRows, kWordPieces, hierarchical);
        timings.push_back(std::chrono::duration<double, std::milli>(Clock::now() - before).count());
        if (matched) require(match.start >= 0, "dense posting benchmark retains a match throughout");
    }
    std::sort(timings.begin(), timings.end());
    const double mean = std::accumulate(timings.begin(), timings.end(), 0.0) / steps;
    const double p95 = timings[steps * 95 / 100];
    std::printf("history=%d matched=%d hierarchical=%d prefill_index_ms=%.4f mean_ms=%.6f p95_ms=%.6f max_ms=%.6f\n",
                size, matched, hierarchical, index_ms, mean, p95, timings.back());
    require(mean < 0.2 && p95 < 0.2, "mean and p95 search plus incremental indexing stay below 0.2 ms");
}

} // namespace

int main() {
    for (bool hierarchical : {false, true}) {
        test_committed_boundary(hierarchical);
        test_recall(hierarchical);
        test_gate_and_refresh(hierarchical);
        for (int size : {32768, 131072}) {
            test_latency(size, false, hierarchical);
            test_latency(size, true, hierarchical);
        }
    }
    std::puts("DFlash2 online retrieval tests passed");
}
