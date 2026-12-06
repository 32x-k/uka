#pragma once

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace tokenizer_test_fixture {
namespace fs = std::filesystem;

class FixtureDirectory {
public:
    FixtureDirectory() {
        std::string path = (fs::current_path() / "tokenizer-fixture-XXXXXX").string();
        if (!mkdtemp(path.data())) {
            throw std::runtime_error("could not create tokenizer fixture directory");
        }
        path_ = path;
    }

    FixtureDirectory(const FixtureDirectory&) = delete;
    FixtureDirectory& operator=(const FixtureDirectory&) = delete;

    ~FixtureDirectory() {
        std::error_code ec;
        fs::remove_all(path_, ec);
    }

    const fs::path& path() const { return path_; }

private:
    fs::path path_;
};

inline std::string cp_utf8(uint32_t cp) {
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

inline std::string byte_unicode(uint8_t b) {
    const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
    uint32_t n = 0;
    for (int x = 0; x < 256; ++x) {
        const bool d = (x >= 33 && x <= 126) || (x >= 161 && x <= 172) || x >= 174;
        if (x == b) return cp_utf8(direct ? b : 256u + n);
        if (!d) ++n;
    }
    return {};
}

inline std::string bytes_unicode(const std::string& s) {
    std::string out;
    for (uint8_t c : s) out += byte_unicode(c);
    return out;
}

inline void put32(std::vector<uint8_t>& b, uint32_t v) {
    for (int i = 0; i < 4; ++i) b.push_back(uint8_t(v >> (8 * i)));
}
inline void put64(std::vector<uint8_t>& b, uint64_t v) {
    for (int i = 0; i < 8; ++i) b.push_back(uint8_t(v >> (8 * i)));
}
inline void putstr(std::vector<uint8_t>& b, const std::string& s) {
    put64(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}
inline void kv_string(std::vector<uint8_t>& b, const char* key, const std::string& v) {
    putstr(b, key); put32(b, 8); putstr(b, v);
}
inline void kv_bool(std::vector<uint8_t>& b, const char* key, bool v) {
    putstr(b, key); put32(b, 7); b.push_back(v ? 1 : 0);
}
inline void kv_strings(std::vector<uint8_t>& b, const char* key, const std::vector<std::string>& vals) {
    putstr(b, key); put32(b, 9); put32(b, 8); put64(b, vals.size());
    for (const auto& v : vals) putstr(b, v);
}

inline void write_fixture(const fs::path& path, bool qwen4, bool ignore) {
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

    tokens.insert(tokens.end(), {"ab", "aa", "ba", "aba", "aaaa", "abc"});

    const std::vector<std::string> merges = {
        bytes_unicode(" ") + " h",
        bytes_unicode(" h") + " e",
        bytes_unicode(" he") + " l",
        bytes_unicode(" hel") + " l",
        bytes_unicode(" hell") + " o",
        "2 0", "20 2", "202 4",
        "w o", "wo r", "wor l", "worl d",
        "a b", "a a", "b a", "ab a", "aa aa", "ab c",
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
    f.close();
    if (!f) throw std::runtime_error("could not write " + path.string());
}

} // namespace tokenizer_test_fixture
