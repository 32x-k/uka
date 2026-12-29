#include "uka/tokenizer.hpp"
#include "tokenizer_test_fixture.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <set>

namespace {

struct ByteUnicodeTable {
    std::string byte_to_utf8[256];

    static std::string cp_to_utf8(uint32_t cp) {
        std::string s;
        if (cp < 0x80) {
            s.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
        return s;
    }

    ByteUnicodeTable() {
        bool direct[256] = {};
        for (int b = 33; b <= 126; ++b) direct[b] = true;
        for (int b = 161; b <= 172; ++b) direct[b] = true;
        for (int b = 174; b <= 255; ++b) direct[b] = true;
        uint32_t n = 0;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : (256u + n++);
            byte_to_utf8[b] = cp_to_utf8(cp);
        }
    }
};

const ByteUnicodeTable& byte_table() {
    static const ByteUnicodeTable t;
    return t;
}

struct StreamReader {
    std::ifstream& f;
    template <typename T>
    bool read(T& v) {
        return static_cast<bool>(f.read(reinterpret_cast<char*>(&v), sizeof(T)));
    }
    bool read_str(std::string& s) {
        uint64_t n = 0;
        if (!read(n)) return false;
        s.resize(static_cast<size_t>(n));
        return n == 0 || static_cast<bool>(f.read(s.data(), static_cast<std::streamsize>(n)));
    }
    bool skip(size_t n) {
        f.seekg(static_cast<std::streamoff>(n), std::ios::cur);
        return static_cast<bool>(f);
    }
};

size_t scalar_bytes(uint32_t vt) {
    switch (vt) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

bool skip_val(StreamReader& r, uint32_t vt) {
    if (size_t s = scalar_bytes(vt); s > 0) return r.skip(s);
    if (vt == 8) {
        uint64_t n = 0;
        return r.read(n) && r.skip(static_cast<size_t>(n));
    }
    if (vt == 9) {
        uint32_t et = 0;
        uint64_t cnt = 0;
        if (!r.read(et) || !r.read(cnt)) return false;
        if (size_t s = scalar_bytes(et); s > 0) return r.skip(static_cast<size_t>(cnt) * s);
        for (uint64_t i = 0; i < cnt; ++i) {
            if (!skip_val(r, et)) return false;
        }
        return true;
    }
    return false;
}

struct LegacyVocab {
    std::unordered_map<std::string, int32_t> piece_to_id;
    std::unordered_map<std::string, int32_t> merge_ranks;
    std::vector<std::string> special_tokens;

    bool load(const std::string& path, std::string& err) {
        namespace fs = std::filesystem;
        std::string target = path;
        if (fs::is_directory(path)) {
            std::vector<std::string> files;
            for (const auto& e : fs::directory_iterator(path)) {
                if (e.is_regular_file() && e.path().extension() == ".gguf") {
                    files.push_back(e.path().string());
                }
            }
            std::sort(files.begin(), files.end());
            if (files.empty()) {
                err = "No .gguf found for tokenizer in " + path;
                return false;
            }
            target = files[0];
        }

        std::ifstream f(target, std::ios::binary);
        if (!f) {
            err = "Cannot open GGUF for tokenizer: " + target;
            return false;
        }
        StreamReader r{f};
        char magic[4];
        uint32_t ver = 0;
        uint64_t n_tensors = 0, n_kv = 0;
        if (!r.read(magic) || std::memcmp(magic, "GGUF", 4) != 0 ||
            !r.read(ver) || !r.read(n_tensors) || !r.read(n_kv)) {
            err = "Invalid GGUF header in " + target;
            return false;
        }

        bool have_tokens = false;
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key;
            uint32_t vt = 0;
            if (!r.read_str(key) || !r.read(vt)) {
                err = "Failed reading KV key";
                return false;
            }
            if (key == "tokenizer.ggml.tokens" && vt == 9) {
                uint32_t et = 0;
                uint64_t cnt = 0;
                if (!r.read(et) || !r.read(cnt) || et != 8) {
                    err = "Bad tokens array";
                    return false;
                }
                piece_to_id.reserve(static_cast<size_t>(cnt));
                for (uint64_t j = 0; j < cnt; ++j) {
                    std::string piece;
                    if (!r.read_str(piece)) {
                        err = "Truncated token string";
                        return false;
                    }
                    piece_to_id[piece] = static_cast<int32_t>(j);
                    if (piece.size() >= 4 && piece.rfind("<|", 0) == 0 &&
                        piece.substr(piece.size() - 2) == "|>") {
                        special_tokens.push_back(piece);
                    }
                }
                have_tokens = true;
            } else if (key == "tokenizer.ggml.merges" && vt == 9) {
                uint32_t et = 0;
                uint64_t cnt = 0;
                if (!r.read(et) || !r.read(cnt) || et != 8) {
                    err = "Bad merges array";
                    return false;
                }
                merge_ranks.reserve(static_cast<size_t>(cnt));
                std::string merge;
                for (uint64_t j = 0; j < cnt; ++j) {
                    if (!r.read_str(merge)) {
                        err = "Truncated merge string";
                        return false;
                    }
                    merge_ranks[merge] = static_cast<int32_t>(j);
                }
            } else {
                if (!skip_val(r, vt)) {
                    err = "Failed skipping KV " + key;
                    return false;
                }
            }
        }
        std::sort(special_tokens.begin(), special_tokens.end(),
                  [](const std::string& a, const std::string& b) { return a.size() > b.size(); });
        if (!have_tokens) {
            err = "No tokenizer.ggml.tokens found in " + target;
            return false;
        }
        return true;
    }
};

std::vector<int32_t> legacy_encode(const LegacyVocab& vocab, const std::string& text,
                                   bool recognize_thinking_tags) {
    std::vector<int32_t> ids;
    size_t pos = 0;

    auto encode_plain = [&](const std::string& chunk) {
        if (chunk.empty()) return;
        std::vector<std::string> syms;
        const auto& bt = byte_table();
        syms.reserve(chunk.size());
        for (unsigned char c : chunk) {
            syms.push_back(bt.byte_to_utf8[c]);
        }

        while (syms.size() >= 2) {
            int32_t best_rank = std::numeric_limits<int32_t>::max();
            size_t best_idx = std::string::npos;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                auto it = vocab.merge_ranks.find(syms[i] + " " + syms[i + 1]);
                if (it != vocab.merge_ranks.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = i;
                }
            }
            if (best_idx == std::string::npos) break;
            syms[best_idx] += syms[best_idx + 1];
            syms.erase(syms.begin() + static_cast<std::ptrdiff_t>(best_idx + 1));
        }

        for (const auto& s : syms) {
            auto it = vocab.piece_to_id.find(s);
            if (it != vocab.piece_to_id.end()) {
                ids.push_back(it->second);
            }
        }
    };

    std::string buf;
    while (pos < text.size()) {
        bool matched = false;
        if (text[pos] == '<' && pos + 1 < text.size() && text[pos + 1] == '|') {
            for (const auto& sp : vocab.special_tokens) {
                if (text.compare(pos, sp.size(), sp) == 0) {
                    encode_plain(buf);
                    buf.clear();
                    auto it = vocab.piece_to_id.find(sp);
                    if (it != vocab.piece_to_id.end()) ids.push_back(it->second);
                    pos += sp.size();
                    matched = true;
                    break;
                }
            }
        }
        if (!matched && recognize_thinking_tags && text[pos] == '<') {
            static const std::string tags[] = {"<think>", "</think>"};
            for (const auto& tag : tags) {
                if (text.compare(pos, tag.size(), tag) != 0) continue;
                const auto it = vocab.piece_to_id.find(tag);
                if (it == vocab.piece_to_id.end()) continue;
                encode_plain(buf);
                buf.clear();
                ids.push_back(it->second);
                pos += tag.size();
                matched = true;
                break;
            }
        }
        if (!matched) {
            buf.push_back(text[pos++]);
        }
    }
    encode_plain(buf);
    return ids;
}

bool matches_reference(const uka::BpeTokenizer& tokenizer, const LegacyVocab& vocab,
                       const std::string& text, bool recognize_thinking_tags) {
    return tokenizer.encode(text, recognize_thinking_tags) ==
           legacy_encode(vocab, text, recognize_thinking_tags);
}

void expect_same(const uka::BpeTokenizer& tokenizer, const LegacyVocab& vocab,
                 const std::string& text, bool recognize_thinking_tags, const char* label) {
    const auto fast = tokenizer.encode(text, recognize_thinking_tags);
    const auto slow = legacy_encode(vocab, text, recognize_thinking_tags);
    if (fast == slow) {
        std::printf("PASS %s (%zu tokens)\n", label, fast.size());
        return;
    }
    const size_t common = std::min(fast.size(), slow.size());
    size_t first = common;
    for (size_t i = 0; i < common; ++i) {
        if (fast[i] != slow[i]) {
            first = i;
            break;
        }
    }
    std::fprintf(stderr, "FAIL %s: fast=%zu tokens slow=%zu tokens first_diff=%zu fast_id=%d slow_id=%d\n",
                 label, fast.size(), slow.size(), first,
                 first < fast.size() ? fast[first] : -1,
                 first < slow.size() ? slow[first] : -1);
    std::exit(1);
}

std::vector<int32_t> ordered_set_encode_plain(const LegacyVocab& vocab, const std::string& chunk) {
    if (chunk.empty()) return {};
    constexpr size_t npos = std::numeric_limits<size_t>::max();
    struct Node {
        std::string piece;
        size_t prev = npos;
        size_t next = npos;
        size_t start = 0;
    };
    struct PairKey {
        int32_t rank;
        size_t start;
        size_t left;
        size_t right;
        bool operator<(const PairKey& other) const {
            if (rank != other.rank) return rank < other.rank;
            if (start != other.start) return start < other.start;
            if (left != other.left) return left < other.left;
            return right < other.right;
        }
    };

    std::vector<Node> nodes(chunk.size());
    const auto& bt = byte_table();
    for (size_t i = 0; i < chunk.size(); ++i) {
        nodes[i].piece = bt.byte_to_utf8[static_cast<unsigned char>(chunk[i])];
        nodes[i].prev = i == 0 ? npos : i - 1;
        nodes[i].next = i + 1 == chunk.size() ? npos : i + 1;
        nodes[i].start = i;
    }

    std::set<PairKey> active;
    auto rank_of = [&](size_t left, size_t right, int32_t& rank) {
        std::string key;
        key.reserve(nodes[left].piece.size() + nodes[right].piece.size() + 1);
        key += nodes[left].piece;
        key.push_back(' ');
        key += nodes[right].piece;
        const auto it = vocab.merge_ranks.find(key);
        if (it == vocab.merge_ranks.end()) return false;
        rank = it->second;
        return true;
    };
    auto insert_pair = [&](size_t left, size_t right) {
        int32_t rank = 0;
        if (rank_of(left, right, rank)) active.insert({rank, nodes[left].start, left, right});
    };
    auto erase_pair = [&](size_t left, size_t right) {
        int32_t rank = 0;
        if (rank_of(left, right, rank)) active.erase({rank, nodes[left].start, left, right});
    };
    for (size_t i = 0; i + 1 < chunk.size(); ++i) insert_pair(i, i + 1);

    while (!active.empty()) {
        const PairKey pair = *active.begin();
        active.erase(active.begin());
        Node& left = nodes[pair.left];
        Node& right = nodes[pair.right];
        const size_t left_prev = left.prev;
        const size_t right_next = right.next;
        if (left_prev != npos) erase_pair(left_prev, pair.left);
        if (right_next != npos) erase_pair(pair.right, right_next);

        left.piece += right.piece;
        left.next = right_next;
        if (right_next != npos) nodes[right_next].prev = pair.left;
        if (left_prev != npos) insert_pair(left_prev, pair.left);
        if (right_next != npos) insert_pair(pair.left, right_next);
    }

    std::vector<int32_t> ids;
    for (size_t i = 0; i != npos; i = nodes[i].next) {
        const auto it = vocab.piece_to_id.find(nodes[i].piece);
        if (it != vocab.piece_to_id.end()) ids.push_back(it->second);
        if (nodes[i].next == npos) break;
    }
    return ids;
}

std::vector<int32_t> ordered_set_encode(const LegacyVocab& vocab, const std::string& text,
                                        bool recognize_thinking_tags) {
    std::vector<int32_t> ids;
    size_t pos = 0;
    std::string buf;
    auto flush = [&] {
        auto encoded = ordered_set_encode_plain(vocab, buf);
        ids.insert(ids.end(), encoded.begin(), encoded.end());
        buf.clear();
    };
    while (pos < text.size()) {
        bool matched = false;
        if (text[pos] == '<' && pos + 1 < text.size() && text[pos + 1] == '|') {
            for (const auto& sp : vocab.special_tokens) {
                if (text.compare(pos, sp.size(), sp) == 0) {
                    flush();
                    const auto it = vocab.piece_to_id.find(sp);
                    if (it != vocab.piece_to_id.end()) ids.push_back(it->second);
                    pos += sp.size();
                    matched = true;
                    break;
                }
            }
        }
        if (!matched && recognize_thinking_tags && text[pos] == '<') {
            static const std::string tags[] = {"<think>", "</think>"};
            for (const auto& tag : tags) {
                if (text.compare(pos, tag.size(), tag) != 0) continue;
                const auto it = vocab.piece_to_id.find(tag);
                if (it == vocab.piece_to_id.end()) continue;
                flush();
                ids.push_back(it->second);
                pos += tag.size();
                matched = true;
                break;
            }
        }
        if (!matched) buf.push_back(text[pos++]);
    }
    flush();
    return ids;
}

std::string all_bytes(bool reverse = false) {
    std::string s;
    for (int round = 0; round < 2; ++round) {
        for (int i = 0; i < 256; ++i) {
            int b = reverse ? 255 - i : i;
            s.push_back(static_cast<char>(b));
        }
    }
    return s;
}

size_t exhaustive_short_strings(const uka::BpeTokenizer& tokenizer, const LegacyVocab& vocab,
                                const std::string& alphabet, std::string& current, int remaining) {
    if (remaining == 0) {
        if (!matches_reference(tokenizer, vocab, current, false)) {
            std::fprintf(stderr, "FAIL exhaustive short string length=%zu\n", current.size());
            std::exit(1);
        }
        return 1;
    }
    size_t count = 0;
    for (char c : alphabet) {
        current.push_back(c);
        count += exhaustive_short_strings(tokenizer, vocab, alphabet, current, remaining - 1);
        current.pop_back();
    }
    return count;
}

} // namespace

int main(int argc, char** argv) {
    std::string model_path;
    if (argc >= 2) {
        model_path = argv[1];
    } else {
        // Test assertions can call std::exit, so use static lifetime for cleanup.
        static const tokenizer_test_fixture::FixtureDirectory fixture;
        const auto path = fixture.path() / "legacy.gguf";
        tokenizer_test_fixture::write_fixture(path, false, false);
        model_path = path.string();
    }
    uka::BpeTokenizer tokenizer;
    std::string err;
    if (!tokenizer.load_from_gguf(model_path, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    LegacyVocab legacy;
    if (!legacy.load(model_path, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }

    expect_same(tokenizer, legacy, "", false, "empty");
    expect_same(tokenizer, legacy, "Hello, world!", false, "english");
    expect_same(tokenizer, legacy, "日本語の文章と英語の text が混在します。絵文字もある: 😀🚀\n", false, "japanese utf8");
    expect_same(tokenizer, legacy, "int main() { for (int i = 0; i < 10; ++i) printf(\"%d\\n\", i); }\n", false, "code");
    expect_same(tokenizer, legacy, "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", false, "same-rank leftmost repetition");
    expect_same(tokenizer, legacy, "abababababababababababababababababababababab", false, "alternating merge ties");
    expect_same(tokenizer, legacy, "!!!\?\?\?---___+++===   \t\t\r\n\r\n", false, "punctuation runs");
    expect_same(tokenizer, legacy, all_bytes(), false, "every byte value");
    expect_same(tokenizer, legacy, all_bytes(true), false, "every byte value reversed");
    expect_same(tokenizer, legacy, "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n", false, "special tokens");
    expect_same(tokenizer, legacy, "before<think>inside</think>after", true, "thinking tags recognized");
    expect_same(tokenizer, legacy, "before<think>inside</think>after", false, "thinking tags plain");
    expect_same(tokenizer, legacy, "<|im_start|><|im_end|><|im_start|>", false, "adjacent special tokens");
    expect_same(tokenizer, legacy, "<|im_", false, "incomplete special-like prefix");

    for (int seed = 0; seed < 96; ++seed) {
        uint32_t x = 0x9e3779b9u + static_cast<uint32_t>(seed) * 747796405u;
        std::string s;
        const size_t len = 24 + static_cast<size_t>(seed % 17) * 9;
        for (size_t i = 0; i < len; ++i) {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            if ((x & 7u) == 0) {
                s.push_back(static_cast<char>(x >> 8));
            } else {
                static const char alphabet[] = "abcabcabcXYZXYZ0123 \n\t_<>|";
                s.push_back(alphabet[(x >> 8) % (sizeof(alphabet) - 1)]);
            }
        }
        expect_same(tokenizer, legacy, s, (seed & 1) != 0, "deterministic fuzz");
    }

    std::string pairs;
    for (int i = 0; i < 18; ++i) pairs += all_bytes(i % 2 != 0);
    expect_same(tokenizer, legacy, pairs, false, "cached initial byte-pair ranks");

    size_t exhaustive_count = 0;
    std::string current;
    for (int len = 1; len <= 12; ++len) {
        exhaustive_count += exhaustive_short_strings(tokenizer, legacy, "ab", current, len);
    }
    for (int len = 1; len <= 8; ++len) {
        exhaustive_count += exhaustive_short_strings(tokenizer, legacy, "abc", current, len);
    }
    std::printf("PASS exhaustive short alphabet tie cases (%zu cases)\n", exhaustive_count);

    if (argc >= 3) {
        std::ifstream in(argv[2], std::ios::binary);
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        std::string prefix = text.substr(0, 16384);
        expect_same(tokenizer, legacy, prefix, true, "16KiB corpus prefix");

        const auto fast = tokenizer.encode(text, true);
        const auto ordered = ordered_set_encode(legacy, text, true);
        if (fast != ordered) {
            std::fprintf(stderr, "FAIL full corpus ordered-set cross-check: fast=%zu ordered=%zu tokens\n",
                         fast.size(), ordered.size());
            return 1;
        }
        std::printf("PASS full corpus ordered-set cross-check (%zu bytes, %zu tokens)\n",
                    text.size(), fast.size());
    }

    std::puts("All tokenizer exactness tests passed.");
    return 0;
}
