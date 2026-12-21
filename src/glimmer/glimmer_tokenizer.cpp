#include "uka/glimmer_tokenizer.hpp"

#include "uka/glimmer_json.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>

namespace uka::glimmer {
namespace {

// ---------------------------------------------------------------------------
// UTF-8
// ---------------------------------------------------------------------------
struct Utf8 {
    uint32_t cp = 0;
    size_t len = 1;
};

Utf8 utf8_next(std::string_view text, size_t i) {
    const auto byte = [&](size_t k) { return static_cast<uint8_t>(text[k]); };
    const uint8_t b0 = byte(i);
    if (b0 < 0x80) return {b0, 1};
    if ((b0 & 0xE0) == 0xC0 && i + 1 < text.size() && (byte(i + 1) & 0xC0) == 0x80) {
        return {static_cast<uint32_t>((b0 & 0x1F) << 6) | (byte(i + 1) & 0x3F), 2};
    }
    if ((b0 & 0xF0) == 0xE0 && i + 2 < text.size() && (byte(i + 1) & 0xC0) == 0x80 &&
        (byte(i + 2) & 0xC0) == 0x80) {
        return {static_cast<uint32_t>((b0 & 0x0F) << 12) |
                    static_cast<uint32_t>((byte(i + 1) & 0x3F) << 6) | (byte(i + 2) & 0x3F),
                3};
    }
    if ((b0 & 0xF8) == 0xF0 && i + 3 < text.size() && (byte(i + 1) & 0xC0) == 0x80 &&
        (byte(i + 2) & 0xC0) == 0x80 && (byte(i + 3) & 0xC0) == 0x80) {
        return {static_cast<uint32_t>((b0 & 0x07) << 18) |
                    static_cast<uint32_t>((byte(i + 1) & 0x3F) << 12) |
                    static_cast<uint32_t>((byte(i + 2) & 0x3F) << 6) | (byte(i + 3) & 0x3F),
                4};
    }
    // Invalid UTF-8: keep the byte as a Latin-1 codepoint so nothing is lost.
    return {b0, 1};
}

void utf8_append(std::string& out, uint32_t cp) {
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

// ---------------------------------------------------------------------------
// GPT-2 / ByteLevel byte <-> printable-codepoint table
// ---------------------------------------------------------------------------
struct ByteTable {
    uint32_t byte_to_cp[256] = {};
    std::unordered_map<uint32_t, uint8_t> cp_to_byte;

    ByteTable() {
        bool seen[256] = {};
        std::vector<int> bytes;
        for (int b = 0x21; b <= 0x7E; ++b) bytes.push_back(b);
        for (int b = 0xA1; b <= 0xAC; ++b) bytes.push_back(b);
        for (int b = 0xAE; b <= 0xFF; ++b) bytes.push_back(b);
        std::vector<int> cps = bytes;
        int next = 0;
        for (int b : bytes) seen[b] = true;
        for (int b = 0; b < 256; ++b) {
            if (!seen[b]) {
                bytes.push_back(b);
                cps.push_back(256 + next);
                ++next;
            }
        }
        for (size_t i = 0; i < bytes.size(); ++i) {
            byte_to_cp[bytes[i]] = static_cast<uint32_t>(cps[i]);
            cp_to_byte[static_cast<uint32_t>(cps[i])] = static_cast<uint8_t>(bytes[i]);
        }
    }
};

const ByteTable& byte_table() {
    static const ByteTable table;
    return table;
}

// ---------------------------------------------------------------------------
// Unicode category approximation
//
// The pre-tokenizer regex needs \p{L}, \p{N}, \p{M}, \p{Lu}, \p{Ll}, and
// \p{Lo}/\p{Lm}.  A full ICU dependency is not warranted for this runner, so
// the ranges below cover the scripts the model actually sees (Latin, Greek,
// Cyrillic, Arabic, Hebrew, Indic, CJK, Hiragana/Katakana, Hangul).  Letters
// outside these ranges are treated as punctuation, which matches the regex for
// emoji and symbols.
// ---------------------------------------------------------------------------
bool is_space(uint32_t c) {
    return c == 0x09 || c == 0x0A || c == 0x0B || c == 0x0C || c == 0x0D || c == 0x20 ||
           c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
           c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

bool is_digit(uint32_t c) {
    if (c >= '0' && c <= '9') return true;
    return (c >= 0x0660 && c <= 0x0669) || (c >= 0x06F0 && c <= 0x06F9) ||
           (c >= 0x0966 && c <= 0x096F) || (c >= 0x09E6 && c <= 0x09EF) ||
           (c >= 0x0A66 && c <= 0x0A6F) || (c >= 0x0AE6 && c <= 0x0AEF) ||
           (c >= 0x0B66 && c <= 0x0B6F) || (c >= 0x0BE6 && c <= 0x0BEF) ||
           (c >= 0x0C66 && c <= 0x0C6F) || (c >= 0x0CE6 && c <= 0x0CEF) ||
           (c >= 0x0D66 && c <= 0x0D6F) || (c >= 0x0E50 && c <= 0x0E59) ||
           (c >= 0x0ED0 && c <= 0x0ED9) || (c >= 0x0F20 && c <= 0x0F29) ||
           (c >= 0x1040 && c <= 0x1049) || (c >= 0x17E0 && c <= 0x17E9) ||
           (c >= 0x1810 && c <= 0x1819) || (c >= 0x1946 && c <= 0x194F) ||
           (c >= 0x19D0 && c <= 0x19D9) || (c >= 0x1A80 && c <= 0x1A89) ||
           (c >= 0x1A90 && c <= 0x1A99) || (c >= 0x1B50 && c <= 0x1B59) ||
           (c >= 0x1BB0 && c <= 0x1BB9) || (c >= 0x1C40 && c <= 0x1C49) ||
           (c >= 0x1C50 && c <= 0x1C59) || (c >= 0xA620 && c <= 0xA629) ||
           (c >= 0xA8D0 && c <= 0xA8D9) || (c >= 0xA900 && c <= 0xA909) ||
           (c >= 0xA9D0 && c <= 0xA9D9) || (c >= 0xAA50 && c <= 0xAA59) ||
           (c >= 0xABF0 && c <= 0xABF9) || (c >= 0xFF10 && c <= 0xFF19);
}

bool is_mark(uint32_t c) {
    return (c >= 0x0300 && c <= 0x036F) || (c >= 0x0483 && c <= 0x0489) ||
           (c >= 0x0591 && c <= 0x05BD) || (c >= 0x0610 && c <= 0x061A) ||
           (c >= 0x064B && c <= 0x065F) || (c >= 0x0670 && c <= 0x0670) ||
           (c >= 0x06D6 && c <= 0x06DC) || (c >= 0x06DF && c <= 0x06E4) ||
           (c >= 0x06E7 && c <= 0x06E8) || (c >= 0x06EA && c <= 0x06ED) ||
           (c >= 0x0900 && c <= 0x0903) || (c >= 0x093A && c <= 0x093C) ||
           (c >= 0x093E && c <= 0x094F) || (c >= 0x0951 && c <= 0x0957) ||
           (c >= 0x0962 && c <= 0x0963) || (c >= 0x0981 && c <= 0x0983) ||
           (c >= 0x09BC && c <= 0x09BC) || (c >= 0x09BE && c <= 0x09C4) ||
           (c >= 0x09C7 && c <= 0x09C8) || (c >= 0x09CB && c <= 0x09CD) ||
           (c >= 0x09D7 && c <= 0x09D7) || (c >= 0x09E2 && c <= 0x09E3) ||
           (c >= 0x0A01 && c <= 0x0A03) || (c >= 0x0A3C && c <= 0x0A51) ||
           (c >= 0x0A70 && c <= 0x0A71) || (c >= 0x0A75 && c <= 0x0A75) ||
           (c >= 0x0A81 && c <= 0x0A83) || (c >= 0x0ABC && c <= 0x0ACD) ||
           (c >= 0x0AE2 && c <= 0x0AE3) || (c >= 0x0B01 && c <= 0x0B03) ||
           (c >= 0x0B3C && c <= 0x0B4D) || (c >= 0x0B56 && c <= 0x0B57) ||
           (c >= 0x0B62 && c <= 0x0B63) || (c >= 0x0B82 && c <= 0x0B82) ||
           (c >= 0x0BBE && c <= 0x0BCD) || (c >= 0x0BD7 && c <= 0x0BD7) ||
           (c >= 0x0C00 && c <= 0x0C04) || (c >= 0x0C3E && c <= 0x0C56) ||
           (c >= 0x0C62 && c <= 0x0C63) || (c >= 0x0C81 && c <= 0x0C83) ||
           (c >= 0x0CBC && c <= 0x0CD6) || (c >= 0x0CE2 && c <= 0x0CE3) ||
           (c >= 0x0D00 && c <= 0x0D03) || (c >= 0x0D3B && c <= 0x0D4D) ||
           (c >= 0x0D57 && c <= 0x0D57) || (c >= 0x0D62 && c <= 0x0D63) ||
           (c >= 0x0D82 && c <= 0x0D83) || (c >= 0x0DCA && c <= 0x0DF3) ||
           (c >= 0x0E31 && c <= 0x0E31) || (c >= 0x0E34 && c <= 0x0E3A) ||
           (c >= 0x0E47 && c <= 0x0E4E) || (c >= 0x0EB1 && c <= 0x0EB1) ||
           (c >= 0x0EB4 && c <= 0x0EBC) || (c >= 0x0EC8 && c <= 0x0ECD) ||
           (c >= 0x0F18 && c <= 0x0F19) || (c >= 0x0F35 && c <= 0x0F35) ||
           (c >= 0x0F37 && c <= 0x0F37) || (c >= 0x0F39 && c <= 0x0F39) ||
           (c >= 0x0F3E && c <= 0x0F3F) || (c >= 0x0F71 && c <= 0x0F84) ||
           (c >= 0x0F86 && c <= 0x0F87) || (c >= 0x0F8D && c <= 0x0F97) ||
           (c >= 0x0F99 && c <= 0x0FBC) || (c >= 0x0FC6 && c <= 0x0FC6) ||
           (c >= 0x1AB0 && c <= 0x1AFF) || (c >= 0x1DC0 && c <= 0x1DFF) ||
           (c >= 0x20D0 && c <= 0x20F0) || (c >= 0x2CEF && c <= 0x2CF1) ||
           (c >= 0x2D7F && c <= 0x2D7F) || (c >= 0x302A && c <= 0x302F) ||
           (c >= 0x3099 && c <= 0x309A) || (c >= 0xA66F && c <= 0xA672) ||
           (c >= 0xA674 && c <= 0xA67D) || (c >= 0xA69E && c <= 0xA69F) ||
           (c >= 0xA6F0 && c <= 0xA6F1) || (c >= 0xA802 && c <= 0xA802) ||
           (c >= 0xA806 && c <= 0xA806) || (c >= 0xA80B && c <= 0xA80B) ||
           (c >= 0xA823 && c <= 0xA827) || (c >= 0xA880 && c <= 0xA881) ||
           (c >= 0xA8B4 && c <= 0xA8C5) || (c >= 0xA8E0 && c <= 0xA8F1) ||
           (c >= 0xA926 && c <= 0xA92D) || (c >= 0xA947 && c <= 0xA953) ||
           (c >= 0xA980 && c <= 0xA983) || (c >= 0xA9B3 && c <= 0xA9C0) ||
           (c >= 0xA9E5 && c <= 0xA9E5) || (c >= 0xAA29 && c <= 0xAA36) ||
           (c >= 0xAA43 && c <= 0xAA43) || (c >= 0xAA4C && c <= 0xAA4D) ||
           (c >= 0xAA7B && c <= 0xAA7D) || (c >= 0xAAB0 && c <= 0xAAB0) ||
           (c >= 0xAAB2 && c <= 0xAAB4) || (c >= 0xAAB7 && c <= 0xAAB8) ||
           (c >= 0xAABE && c <= 0xAABF) || (c >= 0xAAC1 && c <= 0xAAC1) ||
           (c >= 0xAAEB && c <= 0xAAEF) || (c >= 0xAAF5 && c <= 0xAAF6) ||
           (c >= 0xABE3 && c <= 0xABEA) || (c >= 0xABEC && c <= 0xABED) ||
           (c >= 0xFB1E && c <= 0xFB1E) || (c >= 0xFE00 && c <= 0xFE0F) ||
           (c >= 0xFE20 && c <= 0xFE2F) || (c >= 0x101FD && c <= 0x101FD) ||
           (c >= 0x10A01 && c <= 0x10A0F) || (c >= 0x10A38 && c <= 0x10A3F) ||
           (c >= 0x11000 && c <= 0x11002) || (c >= 0x11038 && c <= 0x11046) ||
           (c >= 0x1D165 && c <= 0x1D169) || (c >= 0x1D16D && c <= 0x1D182) ||
           (c >= 0x1D185 && c <= 0x1D18B) || (c >= 0x1D1AA && c <= 0x1D1AD) ||
           (c >= 0x1D242 && c <= 0x1D244) || (c >= 0x1E000 && c <= 0x1E02F);
}

bool is_letter(uint32_t c) {
    if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) return true;
    if (c < 0xAA) return false;
    if (is_space(c) || is_digit(c) || is_mark(c)) return false;
    if (c == 0xAA || c == 0xB5 || c == 0xBA) return true;
    if (c >= 0xC0 && c <= 0x2C1) return true;
    if (c >= 0x2C6 && c <= 0x2D1) return true;
    if (c >= 0x2E0 && c <= 0x2E4) return true;
    if (c >= 0x370 && c <= 0x374) return true;
    if (c >= 0x376 && c <= 0x377) return true;
    if (c >= 0x37A && c <= 0x37D) return true;
    if (c == 0x37F || c == 0x386) return true;
    if (c >= 0x388 && c <= 0x3F5) return true;
    if (c >= 0x3F7 && c <= 0x481) return true;
    if (c >= 0x48A && c <= 0x52F) return true;
    if (c >= 0x531 && c <= 0x556) return true;
    if (c >= 0x559 && c <= 0x55F) return true;
    if (c >= 0x561 && c <= 0x587) return true;
    if (c >= 0x5D0 && c <= 0x5EA) return true;
    if (c >= 0x5EF && c <= 0x5F2) return true;
    if (c >= 0x620 && c <= 0x64A) return true;
    if (c >= 0x66E && c <= 0x66F) return true;
    if (c >= 0x671 && c <= 0x6D3) return true;
    if (c == 0x6D5 || (c >= 0x6E5 && c <= 0x6E6)) return true;
    if (c >= 0x6EE && c <= 0x6EF) return true;
    if (c >= 0x6FA && c <= 0x6FC) return true;
    if (c == 0x6FF) return true;
    if (c >= 0x710 && c <= 0x72F) return true;
    if (c >= 0x74D && c <= 0x7A5) return true;
    if (c == 0x7B1) return true;
    if (c >= 0x7CA && c <= 0x7EA) return true;
    if (c >= 0x800 && c <= 0x815) return true;
    if (c >= 0x840 && c <= 0x858) return true;
    if (c >= 0x900 && c <= 0x97F) return true;
    if (c >= 0x980 && c <= 0x9FF) return true;
    if (c >= 0xA00 && c <= 0xA7F) return true;
    if (c >= 0xA80 && c <= 0xAFF) return true;
    if (c >= 0xB00 && c <= 0xB7F) return true;
    if (c >= 0xB80 && c <= 0xBFF) return true;
    if (c >= 0xC00 && c <= 0xC7F) return true;
    if (c >= 0xC80 && c <= 0xCFF) return true;
    if (c >= 0xD00 && c <= 0xD7F) return true;
    if (c >= 0xD80 && c <= 0xDFF) return true;
    if (c >= 0xE00 && c <= 0xE7F) return true;
    if (c >= 0xE80 && c <= 0xEFF) return true;
    if (c >= 0xF00 && c <= 0xFFF) return true;
    if (c >= 0x1000 && c <= 0x109F) return true;
    if (c >= 0x10A0 && c <= 0x10FF) return true;
    if (c >= 0x1100 && c <= 0x11FF) return true;
    if (c >= 0x1200 && c <= 0x137F) return true;
    if (c >= 0x1380 && c <= 0x139F) return true;
    if (c >= 0x13A0 && c <= 0x13FF) return true;
    if (c >= 0x1400 && c <= 0x167F) return true;
    if (c >= 0x1681 && c <= 0x169A) return true;
    if (c >= 0x16A0 && c <= 0x16EA) return true;
    if (c >= 0x16EE && c <= 0x16F8) return true;
    if (c >= 0x1700 && c <= 0x17FF) return true;
    if (c >= 0x1800 && c <= 0x18AF) return true;
    if (c >= 0x1900 && c <= 0x19FF) return true;
    if (c >= 0x1A00 && c <= 0x1AAF) return true;
    if (c >= 0x1B00 && c <= 0x1BFF) return true;
    if (c >= 0x1C00 && c <= 0x1CFF) return true;
    if (c >= 0x1D00 && c <= 0x1DFF) return true;
    if (c >= 0x1E00 && c <= 0x1FFF) return true;
    if (c >= 0x2000 && c <= 0x206F) return false; // punctuation/space block
    if (c >= 0x2070 && c <= 0x209F) return true;
    if (c >= 0x20A0 && c <= 0x20CF) return false; // currency
    if (c >= 0x20D0 && c <= 0x20FF) return false; // marks handled above
    if (c >= 0x2100 && c <= 0x214F) return true;  // letterlike symbols
    if (c >= 0x2C00 && c <= 0x2DFF) return true;
    if (c >= 0x2E80 && c <= 0x2FFF) return true;
    if (c >= 0x3000 && c <= 0x303F) return false; // CJK punctuation
    if (c >= 0x3040 && c <= 0x30FF) return true;
    if (c >= 0x3100 && c <= 0x31FF) return true;
    if (c >= 0x3200 && c <= 0x33FF) return true;
    if (c >= 0x3400 && c <= 0x4DBF) return true;
    if (c >= 0x4E00 && c <= 0x9FFF) return true;
    if (c >= 0xA000 && c <= 0xA4CF) return true;
    if (c >= 0xA500 && c <= 0xA63F) return true;
    if (c >= 0xA640 && c <= 0xA69F) return true;
    if (c >= 0xA700 && c <= 0xA7FF) return true;
    if (c >= 0xA800 && c <= 0xA82F) return true;
    if (c >= 0xA840 && c <= 0xA87F) return true;
    if (c >= 0xA880 && c <= 0xA8DF) return true;
    if (c >= 0xA8E0 && c <= 0xA8FF) return true;
    if (c >= 0xA900 && c <= 0xA97F) return true;
    if (c >= 0xA980 && c <= 0xA9DF) return true;
    if (c >= 0xAA00 && c <= 0xAAFF) return true;
    if (c >= 0xAB00 && c <= 0xAB6F) return true;
    if (c >= 0xAB70 && c <= 0xABBF) return true;
    if (c >= 0xABC0 && c <= 0xABFF) return true;
    if (c >= 0xAC00 && c <= 0xD7AF) return true;
    if (c >= 0xD7B0 && c <= 0xD7FF) return true;
    if (c >= 0xF900 && c <= 0xFAFF) return true;
    if (c >= 0xFB00 && c <= 0xFB4F) return true;
    if (c >= 0xFB50 && c <= 0xFDFF) return true;
    if (c >= 0xFE70 && c <= 0xFEFE) return true;
    if (c >= 0xFF21 && c <= 0xFF3A) return true;
    if (c >= 0xFF41 && c <= 0xFF5A) return true;
    if (c >= 0xFF66 && c <= 0xFFDC) return true;
    if (c >= 0x10000 && c <= 0x1000B) return true;
    if (c >= 0x1000D && c <= 0x10026) return true;
    if (c >= 0x10028 && c <= 0x1003A) return true;
    if (c >= 0x1003C && c <= 0x1003D) return true;
    if (c >= 0x1003F && c <= 0x1004D) return true;
    if (c >= 0x10050 && c <= 0x1005D) return true;
    if (c >= 0x10080 && c <= 0x100FA) return true;
    if (c >= 0x10280 && c <= 0x102D0) return true;
    if (c >= 0x10300 && c <= 0x1034A) return true;
    if (c >= 0x10380 && c <= 0x1039D) return true;
    if (c >= 0x10400 && c <= 0x1049D) return true;
    if (c >= 0x10800 && c <= 0x10805) return true;
    if (c >= 0x10808 && c <= 0x10835) return true;
    if (c >= 0x10837 && c <= 0x10838) return true;
    if (c == 0x1083C) return true;
    if (c >= 0x1083F && c <= 0x10855) return true;
    if (c >= 0x10900 && c <= 0x1091B) return true;
    if (c >= 0x10A00 && c <= 0x10A33) return true;
    if (c >= 0x10A60 && c <= 0x10A7C) return true;
    if (c >= 0x10B00 && c <= 0x10B35) return true;
    if (c >= 0x10B40 && c <= 0x10B55) return true;
    if (c >= 0x10B60 && c <= 0x10B72) return true;
    if (c >= 0x10C00 && c <= 0x10C48) return true;
    if (c >= 0x11003 && c <= 0x11037) return true;
    if (c >= 0x11083 && c <= 0x110AF) return true;
    if (c >= 0x12000 && c <= 0x12399) return true;
    if (c >= 0x13000 && c <= 0x1342E) return true;
    if (c >= 0x16800 && c <= 0x16A38) return true;
    if (c >= 0x16F00 && c <= 0x16F44) return true;
    if (c >= 0x1B000 && c <= 0x1B001) return true;
    if (c >= 0x1D400 && c <= 0x1D7CB) return true;
    if (c >= 0x1E800 && c <= 0x1E8C4) return true;
    if (c >= 0x1EE00 && c <= 0x1EEBB) return true;
    if (c >= 0x20000 && c <= 0x2FA1F) return true;
    if (c >= 0x30000 && c <= 0x3134A) return true;
    return false;
}

bool is_upper(uint32_t c) {
    if (c >= 'A' && c <= 'Z') return true;
    if (c >= 0xC0 && c <= 0xD6) return true;
    if (c >= 0xD8 && c <= 0xDE) return true;
    if (c >= 0x391 && c <= 0x3A9) return true;
    if (c >= 0x400 && c <= 0x40F) return true;
    if (c >= 0x410 && c <= 0x42F) return true;
    if (c >= 0x531 && c <= 0x556) return true;
    if (c >= 0x10A0 && c <= 0x10C5) return true;
    if (c >= 0x1E00 && c <= 0x1EFF) return (c % 2) == 0;
    if (c >= 0x2C00 && c <= 0x2C2F) return true;
    if (c >= 0xFF21 && c <= 0xFF3A) return true;
    if (c >= 0x1D400 && c <= 0x1D419) return true;
    if (c >= 0x1D434 && c <= 0x1D44D) return true;
    if (c >= 0x1D468 && c <= 0x1D481) return true;
    return false;
}

bool is_lower(uint32_t c) {
    if (c >= 'a' && c <= 'z') return true;
    if (c >= 0xDF && c <= 0xF6) return true;
    if (c >= 0xF8 && c <= 0xFF) return true;
    if (c >= 0x3B1 && c <= 0x3C9) return true;
    if (c >= 0x430 && c <= 0x44F) return true;
    if (c >= 0x450 && c <= 0x45F) return true;
    if (c >= 0x561 && c <= 0x587) return true;
    if (c >= 0x1E00 && c <= 0x1EFF) return (c % 2) == 1;
    if (c >= 0x2C30 && c <= 0x2C5F) return true;
    if (c >= 0xFF41 && c <= 0xFF5A) return true;
    if (c >= 0x1D41A && c <= 0x1D433) return true;
    if (c >= 0x1D44E && c <= 0x1D467) return true;
    if (c >= 0x1D482 && c <= 0x1D49B) return true;
    return false;
}

// \p{Lu}|\p{Lt}|\p{Lm}|\p{Lo}|\p{M}
bool upperish(uint32_t c) {
    return is_upper(c) || is_mark(c) || (is_letter(c) && !is_upper(c) && !is_lower(c));
}

// \p{Ll}|\p{Lm}|\p{Lo}|\p{M}
bool lowerish(uint32_t c) {
    return is_lower(c) || is_mark(c) || (is_letter(c) && !is_upper(c) && !is_lower(c));
}

// [^\r\n\p{L}\p{N}]
bool is_prefix_char(uint32_t c) {
    return c != '\r' && c != '\n' && !is_letter(c) && !is_digit(c);
}

// ---------------------------------------------------------------------------
// Pre-tokenizer
// ---------------------------------------------------------------------------
struct Codepoint {
    uint32_t cp = 0;
    size_t begin = 0;
    size_t end = 0;
};

std::vector<Codepoint> decode_codepoints(std::string_view text) {
    std::vector<Codepoint> out;
    out.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
        const Utf8 next = utf8_next(text, i);
        out.push_back({next.cp, i, i + next.len});
        i += next.len;
    }
    return out;
}

bool contraction_letter(uint32_t c, char want) {
    const uint32_t lower = (c >= 'A' && c <= 'Z') ? c + ('a' - 'A') : c;
    return lower == static_cast<uint32_t>(want);
}

// Matches the optional (?i:'s|'t|'re|'ve|'m|'ll|'d) tail at codepoint index i.
size_t match_contraction(const std::vector<Codepoint>& cps, size_t i) {
    const size_t n = cps.size();
    if (i >= n || cps[i].cp != '\'') return i;
    static const char* kSuffixes[] = {"s", "t", "re", "ve", "m", "ll", "d"};
    for (const char* suffix : kSuffixes) {
        size_t k = i + 1;
        size_t s = 0;
        while (suffix[s] != '\0') {
            if (k >= n || !contraction_letter(cps[k].cp, suffix[s])) break;
            ++k;
            ++s;
        }
        if (suffix[s] == '\0') return k;
    }
    return i;
}

// Alt 1: [^\r\n\p{L}\p{N}]? \p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}* \p{Ll}\p{Lm}\p{Lo}\p{M}+ tail
size_t match_letters_1(const std::vector<Codepoint>& cps, size_t i) {
    const size_t n = cps.size();
    size_t j = i;
    if (j < n && is_prefix_char(cps[j].cp)) ++j;
    size_t upper_end = j;
    while (upper_end < n && upperish(cps[upper_end].cp)) ++upper_end;
    // Greedy upper* backtracks until a lower+ run can start.  The first hit
    // walking backwards (including the zero-upper case) gives the longest
    // overall match.
    for (size_t at = upper_end;; --at) {
        if (at < n && lowerish(cps[at].cp)) {
            size_t l = at;
            while (l < n && lowerish(cps[l].cp)) ++l;
            return match_contraction(cps, l);
        }
        if (at == j) break;
    }
    return 0;
}

// Alt 2: [^\r\n\p{L}\p{N}]? \p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}+ \p{Ll}\p{Lm}\p{Lo}\p{M}* tail
size_t match_letters_2(const std::vector<Codepoint>& cps, size_t i) {
    const size_t n = cps.size();
    size_t j = i;
    if (j < n && is_prefix_char(cps[j].cp)) ++j;
    size_t u = j;
    while (u < n && upperish(cps[u].cp)) ++u;
    if (u == j) return 0;
    size_t l = u;
    while (l < n && lowerish(cps[l].cp)) ++l;
    return match_contraction(cps, l);
}

size_t match_pretoken(const std::vector<Codepoint>& cps, size_t i) {
    const size_t n = cps.size();
    // \p{N}{1,3}
    if (is_digit(cps[i].cp)) {
        size_t k = i;
        int count = 0;
        while (k < n && is_digit(cps[k].cp) && count < 3) {
            ++k;
            ++count;
        }
        return k;
    }
    // ?[^\s\p{L}\p{N}]+[\r\n/]*
    {
        size_t j = i;
        if (cps[j].cp == ' ') ++j;
        size_t p = j;
        while (p < n && !is_space(cps[p].cp) && !is_letter(cps[p].cp) && !is_digit(cps[p].cp)) {
            ++p;
        }
        if (p > j) {
            while (p < n &&
                   (cps[p].cp == '\r' || cps[p].cp == '\n' || cps[p].cp == '/')) {
                ++p;
            }
            return p;
        }
    }
    // \s*[\r\n]+
    if (is_space(cps[i].cp)) {
        size_t p = i;
        while (p < n && is_space(cps[p].cp)) ++p;
        size_t last_newline_end = 0;
        for (size_t q = i; q < p;) {
            if (cps[q].cp == '\r' || cps[q].cp == '\n') {
                size_t r = q;
                while (r < p && (cps[r].cp == '\r' || cps[r].cp == '\n')) ++r;
                last_newline_end = r;
                q = r;
            } else {
                ++q;
            }
        }
        if (last_newline_end != 0) return last_newline_end;
        // \s+(?!\S): greedy \s+ backtracks by one when a non-space follows.
        if (p == n) return p;
        if (p - i >= 2) return p - 1;
        // Fall through to \s+.
        return p;
    }
    return 0;
}

} // namespace

// ---------------------------------------------------------------------------
// GlimmerTokenizer
// ---------------------------------------------------------------------------
bool GlimmerTokenizer::load(const std::string& path, std::string& error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        error = "cannot open tokenizer.json: " + path;
        return false;
    }
    std::ostringstream buffer;
    buffer << in.rdbuf();
    const std::string text = buffer.str();
    if (text.empty()) {
        error = "empty tokenizer.json";
        return false;
    }

    JsonValue root;
    JsonLimits limits;
    limits.max_values = 16u << 20;
    limits.max_string_bytes = 4u << 20;
    if (!parse_json(text, root, error, limits)) return false;
    if (!root.is_object()) {
        error = "tokenizer.json root is not an object";
        return false;
    }
    const JsonValue* model = root.find("model");
    if (model == nullptr || !model->is_object()) {
        error = "tokenizer.json has no model object";
        return false;
    }
    const JsonValue* vocab = model->find("vocab");
    if (vocab == nullptr || !vocab->is_object()) {
        error = "tokenizer.json has no model.vocab object";
        return false;
    }

    size_t max_id = 0;
    for (const auto& entry : vocab->object) {
        if (!entry.second.is_number() || !entry.second.is_integer || entry.second.integer < 0) {
            error = "tokenizer.json model.vocab has a non-integer id";
            return false;
        }
        max_id = std::max(max_id, static_cast<size_t>(entry.second.integer));
    }
    id_to_piece_.assign(max_id + 1, std::string());
    piece_to_id_.clear();
    piece_to_id_.reserve(vocab->object.size() * 2);
    for (const auto& entry : vocab->object) {
        const int32_t id = static_cast<int32_t>(entry.second.integer);
        id_to_piece_[static_cast<size_t>(id)] = entry.first;
        piece_to_id_.emplace(entry.first, id);
    }

    const JsonValue* merges = model->find("merges");
    if (merges == nullptr || !merges->is_array()) {
        error = "tokenizer.json has no model.merges array";
        return false;
    }
    merge_ranks_.clear();
    merge_ranks_.reserve(merges->array.size() * 2);
    for (size_t rank = 0; rank < merges->array.size(); ++rank) {
        const JsonValue& merge = merges->array[rank];
        std::string left;
        std::string right;
        if (merge.is_array() && merge.array.size() == 2 && merge.array[0].is_string() &&
            merge.array[1].is_string()) {
            left = merge.array[0].string;
            right = merge.array[1].string;
        } else if (merge.is_string()) {
            const size_t split = merge.string.find(' ');
            if (split == std::string::npos) {
                error = "tokenizer.json has a malformed merge string";
                return false;
            }
            left = merge.string.substr(0, split);
            right = merge.string.substr(split + 1);
        } else {
            error = "tokenizer.json has a malformed merge entry";
            return false;
        }
        std::string key = left;
        key.push_back('\0');
        key += right;
        merge_ranks_.emplace(std::move(key), static_cast<int32_t>(rank));
    }

    special_texts_.clear();
    special_ids_.clear();
    special_flags_.assign(id_to_piece_.size(), 0);
    const JsonValue* added = root.find("added_tokens");
    if (added != nullptr && added->is_array()) {
        for (const JsonValue& token : added->array) {
            if (!token.is_object()) continue;
            const JsonValue* content = token.find("content");
            const JsonValue* id = token.find("id");
            if (content == nullptr || !content->is_string() || id == nullptr ||
                !id->is_number() || !id->is_integer || id->integer < 0) {
                continue;
            }
            const int32_t token_id = static_cast<int32_t>(id->integer);
            if (static_cast<size_t>(token_id) >= id_to_piece_.size()) {
                id_to_piece_.resize(static_cast<size_t>(token_id) + 1);
                special_flags_.resize(static_cast<size_t>(token_id) + 1, 0);
            }
            id_to_piece_[static_cast<size_t>(token_id)] = content->string;
            special_texts_.push_back(content->string);
            special_ids_.emplace(content->string, token_id);
            const JsonValue* special = token.find("special");
            special_flags_[static_cast<size_t>(token_id)] =
                (special != nullptr && special->is_bool() && special->boolean) ? 1 : 0;
            if (content->string == "<|begin_of_text|>") bos_id_ = token_id;
            if (content->string == "<|end_of_text|>") eos_id_ = token_id;
        }
    }
    std::sort(special_texts_.begin(), special_texts_.end(),
              [](const std::string& a, const std::string& b) {
                  if (a.size() != b.size()) return a.size() > b.size();
                  return a < b;
              });
    special_texts_.erase(std::unique(special_texts_.begin(), special_texts_.end()),
                         special_texts_.end());
    return true;
}

bool GlimmerTokenizer::is_special(int32_t id) const {
    return id >= 0 && static_cast<size_t>(id) < special_flags_.size() &&
           special_flags_[static_cast<size_t>(id)] != 0;
}

bool GlimmerTokenizer::is_added(int32_t id) const {
    return id >= 0 && static_cast<size_t>(id) < id_to_piece_.size() &&
           !id_to_piece_[static_cast<size_t>(id)].empty() &&
           special_ids_.find(id_to_piece_[static_cast<size_t>(id)]) != special_ids_.end();
}

std::vector<int32_t> GlimmerTokenizer::encode(std::string_view text) const {
    std::vector<int32_t> out;
    size_t plain_start = 0;
    size_t i = 0;
    while (i < text.size()) {
        bool matched = false;
        if (text[i] == '<') {
            for (const std::string& special : special_texts_) {
                if (text.size() - i < special.size()) continue;
                if (text.compare(i, special.size(), special) != 0) continue;
                if (i > plain_start) {
                    const std::vector<int32_t> plain =
                        encode_plain(text.substr(plain_start, i - plain_start));
                    out.insert(out.end(), plain.begin(), plain.end());
                }
                out.push_back(special_ids_.at(special));
                i += special.size();
                plain_start = i;
                matched = true;
                break;
            }
        }
        if (!matched) ++i;
    }
    if (plain_start < text.size()) {
        const std::vector<int32_t> plain =
            encode_plain(text.substr(plain_start, text.size() - plain_start));
        out.insert(out.end(), plain.begin(), plain.end());
    }
    return out;
}

std::vector<int32_t> GlimmerTokenizer::encode_plain(std::string_view text) const {
    std::vector<int32_t> out;
    if (text.empty()) return out;
    const std::vector<Codepoint> cps = decode_codepoints(text);
    size_t i = 0;
    while (i < cps.size()) {
        size_t end = match_letters_1(cps, i);
        if (end == 0) end = match_letters_2(cps, i);
        if (end == 0) end = match_pretoken(cps, i);
        if (end <= i) end = i + 1;
        bpe_segment(text.substr(cps[i].begin, cps[end - 1].end - cps[i].begin), out);
        i = end;
    }
    return out;
}

void GlimmerTokenizer::bpe_segment(std::string_view piece, std::vector<int32_t>& ids) const {
    if (piece.empty()) return;
    const ByteTable& table = byte_table();
    std::vector<std::string> symbols;
    symbols.reserve(piece.size());
    for (const char ch : piece) {
        std::string symbol;
        utf8_append(symbol, table.byte_to_cp[static_cast<uint8_t>(ch)]);
        symbols.push_back(std::move(symbol));
    }

    std::string key;
    while (symbols.size() > 1) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        size_t best_at = symbols.size();
        for (size_t i = 0; i + 1 < symbols.size(); ++i) {
            key.assign(symbols[i]);
            key.push_back('\0');
            key += symbols[i + 1];
            const auto it = merge_ranks_.find(key);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_at = i;
            }
        }
        if (best_at == symbols.size()) break;
        const std::string left = symbols[best_at];
        const std::string right = symbols[best_at + 1];
        std::vector<std::string> merged;
        merged.reserve(symbols.size());
        for (size_t i = 0; i < symbols.size();) {
            if (i + 1 < symbols.size() && symbols[i] == left && symbols[i + 1] == right) {
                merged.push_back(left + right);
                i += 2;
            } else {
                merged.push_back(std::move(symbols[i]));
                ++i;
            }
        }
        symbols.swap(merged);
    }

    for (const std::string& symbol : symbols) {
        const auto it = piece_to_id_.find(symbol);
        if (it != piece_to_id_.end()) {
            ids.push_back(it->second);
            continue;
        }
        // A vocabulary gap should not happen for a well-formed tokenizer.json.
        // Fall back to the individual byte symbols so no input is dropped.
        for (size_t i = 0; i < symbol.size();) {
            const Utf8 next = utf8_next(symbol, i);
            std::string single;
            utf8_append(single, next.cp);
            const auto single_it = piece_to_id_.find(single);
            if (single_it != piece_to_id_.end()) ids.push_back(single_it->second);
            i += next.len;
        }
    }
}

bool GlimmerTokenizer::token_bytes(int32_t id, std::string& out) const {
    out.clear();
    if (id < 0 || static_cast<size_t>(id) >= id_to_piece_.size()) return false;
    const std::string& piece = id_to_piece_[static_cast<size_t>(id)];
    if (piece.empty()) return false;
    const ByteTable& table = byte_table();
    for (size_t i = 0; i < piece.size();) {
        const Utf8 next = utf8_next(piece, i);
        const auto it = table.cp_to_byte.find(next.cp);
        if (it == table.cp_to_byte.end()) return false;
        out.push_back(static_cast<char>(it->second));
        i += next.len;
    }
    return true;
}

std::string GlimmerTokenizer::decode_token(int32_t id, bool skip_special) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_piece_.size()) return std::string();
    if (is_special(id)) return skip_special ? std::string() : id_to_piece_[static_cast<size_t>(id)];
    std::string out;
    if (!token_bytes(id, out)) {
        // Added tokens are not part of the byte-level alphabet; return their
        // literal content rather than dropping it.
        return id_to_piece_[static_cast<size_t>(id)];
    }
    return out;
}

std::string GlimmerTokenizer::decode(std::span<const int32_t> ids, bool skip_special) const {
    std::string out;
    for (const int32_t id : ids) out += decode_token(id, skip_special);
    return out;
}

} // namespace uka::glimmer
