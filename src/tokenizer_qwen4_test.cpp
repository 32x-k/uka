#include "uka/tokenizer.hpp"
#include "tokenizer_test_fixture.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

void require(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", msg);
        std::exit(1);
    }
}

void expect_ids(const uka::BpeTokenizer& tok, const std::string& text,
                const std::vector<int32_t>& want, const char* label) {
    const auto got = tok.encode(text, true);
    if (got == want) {
        std::printf("PASS %s\n", label);
        return;
    }
    std::fprintf(stderr, "FAIL %s got", label);
    for (int32_t id : got) std::fprintf(stderr, " %d", id);
    std::fprintf(stderr, " want");
    for (int32_t id : want) std::fprintf(stderr, " %d", id);
    std::fprintf(stderr, "\n");
    std::exit(1);
}

} // namespace

int main() {
    // Static lifetime also cleans up when a test assertion calls std::exit.
    static const tokenizer_test_fixture::FixtureDirectory fixture;
    const auto& dir = fixture.path();
    const fs::path qwen4_path = dir / "qwen4.gguf";
    const fs::path legacy_path = dir / "legacy.gguf";
    tokenizer_test_fixture::write_fixture(qwen4_path, true, true);
    tokenizer_test_fixture::write_fixture(legacy_path, false, false);

    uka::BpeTokenizer qwen4, legacy;
    std::string err;
    require(qwen4.load_from_gguf(qwen4_path.string(), err), err.c_str());
    require(legacy.load_from_gguf(legacy_path.string(), err), err.c_str());

    expect_ids(qwen4, "加拿大", {260}, "qwen4 ignore_merges whole CJK word");
    expect_ids(qwen4, " hello", {261}, "qwen4 optional-space letter pre-token");
    expect_ids(qwen4, "2024", {'2', '0', '2', '4'}, "qwen4 number pre-tokens block cross-number merges");
    expect_ids(legacy, "2024", {262}, "non-qwen4 tokenizer keeps legacy whole-chunk BPE");
    expect_ids(qwen4, "<|im_start|>加拿大<|im_end|>", {256, 260, 257}, "special tokens around qwen4 text");
    expect_ids(qwen4, "<think>加拿大</think>", {258, 260, 259}, "thinking tags around qwen4 text");

    // MIX1 uses Qwen4 boundaries with BPE enabled. Repeated pieces may
    // emit multiple IDs and cross vector reallocations, never a special tag.
    const auto mix_path = dir / "mix.gguf";
    tokenizer_test_fixture::write_fixture(mix_path, true, false);
    uka::BpeTokenizer mix;
    require(mix.load_from_gguf(mix_path.string(), err), err.c_str());
    std::string repeated;
    std::vector<int32_t> expected;
    for (int i = 0; i < 120; ++i) {
        repeated += " hello2024abc!";
        expected.insert(expected.end(), {261, '2', '0', '2', '4', 269, '!'});
    }
    expect_ids(mix, repeated, expected, "MIX1 repeated independent pre-tokens");
    expected.push_back(256);
    expected.push_back(263);
    expect_ids(mix, repeated + "<|im_start|>world", expected, "MIX1 cache boundary");

    const auto roundtrip = qwen4.decode(qwen4.encode(" hello 加拿大", true));
    require(roundtrip == " hello 加拿大", "qwen4 encode/decode round trip");
    std::printf("PASS qwen4 tokenizer synthetic coverage\n");
    return 0;
}
