#include "uka/tokenizer.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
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

std::string cp_utf8(uint32_t cp) {
    std::string s;
    if (cp < 0x80) s.push_back(char(cp));
    else if (cp < 0x800) {
        s.push_back(char(0xC0 | (cp >> 6)));
        s.push_back(char(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(char(0xE0 | (cp >> 12)));
        s.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(char(0x80 | (cp & 0x3F)));
    }
    return s;
}

std::string byte_unicode(uint8_t b) {
    const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
    uint32_t n = 0;
    for (int x = 0; x < 256; ++x) {
        const bool d = (x >= 33 && x <= 126) || (x >= 161 && x <= 172) || x >= 174;
        if (x == b) return cp_utf8(direct ? b : 256u + n);
        if (!d) ++n;
    }
    return {};
}

std::string bytes_unicode(const std::string& s) {
    std::string out;
    for (uint8_t c : s) out += byte_unicode(c);
    return out;
}

void put32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(uint8_t(v >> (8 * i)));
}
void put64(std::vector<uint8_t>& b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(uint8_t(v >> (8 * i)));
}
void putstr(std::vector<uint8_t>& b, const std::string& s) {
    put64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}
void kv_string(std::vector<uint8_t>& b, const char* key, const std::string& v) {
    putstr(b, key); put32(b, 8); putstr(b, v);
}
void kv_bool(std::vector<uint8_t>& b, const char* key, bool v) {
    putstr(b, key); put32(b, 7); b.push_back(v ? 1 : 0);
}
void kv_strings(std::vector<uint8_t>& b, const char* key, const std::vector<std::string>& vals) {
    putstr(b, key); put32(b, 9); put32(b, 8); put64(b, vals.size());
    for (const auto& v : vals) putstr(b, v);
}

void write_fixture(const fs::path& path, bool qwen4, bool ignore) {
    std::vector<std::string> tokens;
    for (int i = 0; i < 256; ++i) tokens.push_back(byte_unicode(static_cast<uint8_t>(i)));
    tokens.push_back("<|im_start|>"); // 256
    tokens.push_back("<|im_end|>");   // 257
    tokens.push_back("<think>");      // 258
    tokens.push_back("</think>");     // 259
    tokens.push_back(bytes_unicode("加拿大")); // 260
    tokens.push_back(bytes_unicode(" hello")); // 261
    tokens.push_back("2024");                // 262
    tokens.push_back("world");               // 263

    const std::vector<std::string> merges = {
        bytes_unicode(" ") + " h",
        bytes_unicode(" h") + " e",
        bytes_unicode(" he") + " l",
        bytes_unicode(" hel") + " l",
        bytes_unicode(" hell") + " o",
        "2 0", "20 2", "202 4",
        "w o", "wo r", "wor l", "worl d",
    };

    std::vector<uint8_t> out {'G','G','U','F'};
    put32(out, 3);
    put64(out, 0);      // no tensors are needed by the tokenizer loader
    put64(out, 4);      // tokens, merges, pre, ignore_merges
    kv_strings(out, "tokenizer.ggml.tokens", tokens);
    kv_strings(out, "tokenizer.ggml.merges", merges);
    kv_string(out, "tokenizer.ggml.pre", qwen4 ? "qwen4" : "qwen2");
    kv_bool(out, "tokenizer.ggml.ignore_merges", ignore);
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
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
    const fs::path dir = fs::current_path() / "tokenizer-qwen4-fixture";
    fs::create_directories(dir);
    const fs::path qwen4_path = dir / "qwen4.gguf";
    const fs::path legacy_path = dir / "legacy.gguf";
    write_fixture(qwen4_path, true, true);
    write_fixture(legacy_path, false, false);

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

    const auto roundtrip = qwen4.decode(qwen4.encode(" hello 加拿大", true));
    require(roundtrip == " hello 加拿大", "qwen4 encode/decode round trip");
    std::printf("PASS qwen4 tokenizer synthetic coverage\n");
    return 0;
}
