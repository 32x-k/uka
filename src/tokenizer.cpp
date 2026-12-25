#include "uka/tokenizer.hpp"
#include "uka/unicode_categories.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <queue>
#include <sstream>

namespace fs = std::filesystem;

namespace uka {

namespace {

// GPT-2 byte <-> unicode bijection (used by Qwen/GPT-2 GGUF tokenizers)
struct ByteUnicodeTable {
    std::string byte_to_utf8[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte;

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
            std::string u = cp_to_utf8(cp);
            byte_to_utf8[b] = u;
            utf8_to_byte[u] = static_cast<uint8_t>(b);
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


bool unicode_in_ranges(const UnicodeRange* ranges, size_t count, uint32_t cp) {
    size_t lo = 0, hi = count;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (cp < ranges[mid].first) hi = mid;
        else if (cp > ranges[mid].last) lo = mid + 1;
        else return true;
    }
    return false;
}

bool unicode_letter_or_mark(uint32_t cp) {
    return unicode_in_ranges(kUnicodeLRanges, std::size(kUnicodeLRanges), cp) ||
           unicode_in_ranges(kUnicodeMRanges, std::size(kUnicodeMRanges), cp);
}

bool unicode_number(uint32_t cp) {
    return unicode_in_ranges(kUnicodeNRanges, std::size(kUnicodeNRanges), cp);
}

bool unicode_whitespace(uint32_t cp) {
    return (cp >= 0x09 && cp <= 0x0D) || cp == 0x20 || cp == 0x85 || cp == 0xA0 ||
           cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 ||
           cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

struct Utf8Cp {
    uint32_t cp = 0;
    size_t pos = 0;
    size_t len = 1;
};

std::vector<Utf8Cp> decode_utf8_positions(const std::string& text) {
    std::vector<Utf8Cp> out;
    out.reserve(text.size());
    for (size_t i = 0; i < text.size();) {
        const uint8_t c = static_cast<uint8_t>(text[i]);
        uint32_t cp = c;
        size_t len = 1;
        if ((c & 0xE0) == 0xC0 && i + 1 < text.size()) {
            cp = ((c & 0x1Fu) << 6) | (uint32_t(static_cast<uint8_t>(text[i + 1])) & 0x3Fu);
            len = 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < text.size()) {
            cp = ((c & 0x0Fu) << 12) | ((uint32_t(static_cast<uint8_t>(text[i + 1])) & 0x3Fu) << 6) |
                 (uint32_t(static_cast<uint8_t>(text[i + 2])) & 0x3Fu);
            len = 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < text.size()) {
            cp = ((c & 0x07u) << 18) | ((uint32_t(static_cast<uint8_t>(text[i + 1])) & 0x3Fu) << 12) |
                 ((uint32_t(static_cast<uint8_t>(text[i + 2])) & 0x3Fu) << 6) |
                 (uint32_t(static_cast<uint8_t>(text[i + 3])) & 0x3Fu);
            len = 4;
        }
        out.push_back({cp, i, len});
        i += len;
    }
    return out;
}

size_t qwen4_contraction_len(const std::string& text, size_t pos) {
    if (pos >= text.size() || text[pos] != '\'') return 0;
    const auto tail = text.substr(pos + 1, 2);
    if (tail.size() >= 1) {
        const char c = static_cast<char>(tail[0] | 0x20);
        if (c == 's' || c == 't' || c == 'm' || c == 'd') return 2;
    }
    if (tail.size() == 2) {
        const char a = static_cast<char>(tail[0] | 0x20);
        const char b = static_cast<char>(tail[1] | 0x20);
        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
    }
    return 0;
}

// Qwen4 pre-tokenization pattern, evaluated left-to-right in regex alternation order:
// contractions | optional-prefix letters/marks | number | punctuation | newline whitespace |
// non-final whitespace | remaining whitespace.
std::vector<std::pair<size_t, size_t>> qwen4_pretoken_spans(const std::string& text) {
    const auto cps = decode_utf8_positions(text);
    std::vector<std::pair<size_t, size_t>> spans;
    size_t i = 0;
    auto byte_end = [&](size_t cp_index) {
        return cp_index < cps.size() ? cps[cp_index].pos : text.size();
    };
    while (i < cps.size()) {
        const size_t start = cps[i].pos;
        if (size_t n = qwen4_contraction_len(text, start); n != 0) {
            spans.push_back({start, start + n});
            while (i < cps.size() && cps[i].pos < start + n) ++i;
            continue;
        }

        const uint32_t cp = cps[i].cp;
        const bool lm = unicode_letter_or_mark(cp);
        if (lm) {
            size_t j = i + 1;
            while (j < cps.size() && unicode_letter_or_mark(cps[j].cp)) ++j;
            spans.push_back({start, byte_end(j)});
            i = j;
            continue;
        }

        const bool number = unicode_number(cp);
        if (!number && cp != '\r' && cp != '\n' && i + 1 < cps.size() &&
            unicode_letter_or_mark(cps[i + 1].cp)) {
            size_t j = i + 2;
            while (j < cps.size() && unicode_letter_or_mark(cps[j].cp)) ++j;
            spans.push_back({start, byte_end(j)});
            i = j;
            continue;
        }

        if (number) {
            spans.push_back({start, byte_end(i + 1)});
            ++i;
            continue;
        }

        const auto punctuation_at = [&](uint32_t c) {
            return !unicode_whitespace(c) && !unicode_letter_or_mark(c) && !unicode_number(c);
        };
        size_t j = i;
        if (cp == ' ' && i + 1 < cps.size() && punctuation_at(cps[i + 1].cp)) {
            j = i + 1;
        }
        if (j < cps.size() && punctuation_at(cps[j].cp)) {
            while (j < cps.size() && punctuation_at(cps[j].cp)) ++j;
            while (j < cps.size() && (cps[j].cp == '\r' || cps[j].cp == '\n')) ++j;
            spans.push_back({start, byte_end(j)});
            i = j;
            continue;
        }

        if (unicode_whitespace(cp)) {
            j = i;
            size_t last_newline_end = cps.size();
            while (j < cps.size() && unicode_whitespace(cps[j].cp)) {
                if (cps[j].cp == '\r' || cps[j].cp == '\n') last_newline_end = j + 1;
                ++j;
            }
            size_t end_cp = j;
            if (last_newline_end != cps.size()) {
                end_cp = last_newline_end;
            } else if (j < cps.size() && j - i >= 2) {
                end_cp = j - 1; // leave one whitespace byte sequence to attach to the next token
            }
            spans.push_back({start, byte_end(end_cp)});
            i = end_cp;
            continue;
        }

        // Defensive fallback for malformed or unclassified input: emit one codepoint.
        spans.push_back({start, byte_end(i + 1)});
        ++i;
    }
    return spans;
}

std::string bytes_to_gpt2_unicode(const std::string& bytes) {
    const auto& bt = byte_table();
    std::string out;
    out.reserve(bytes.size() * 2);
    for (unsigned char c : bytes) out += bt.byte_to_utf8[c];
    return out;
}

} // namespace

bool BpeTokenizer::load_from_gguf(const std::string& path, std::string& err) {
    std::string target = path;
    if (fs::is_directory(path)) {
        std::vector<std::string> files;
        for (const auto& e : fs::directory_iterator(path)) {
            if (e.is_regular_file() && e.path().extension() == ".gguf") {
                files.push_back(e.path().string());
            }
        }
        std::sort(files.begin(), files.end());
        if (files.empty()) { err = "No .gguf found for tokenizer in " + path; return false; }
        target = files[0];
    }

    std::ifstream f(target, std::ios::binary);
    if (!f) { err = "Cannot open GGUF for tokenizer: " + target; return false; }
    StreamReader r{f};

    char magic[4];
    uint32_t ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!r.read(magic) || std::memcmp(magic, "GGUF", 4) != 0 ||
        !r.read(ver) || !r.read(n_tensors) || !r.read(n_kv)) {
        err = "Invalid GGUF header in " + target;
        return false;
    }

    id_to_piece_.clear();
    piece_to_id_.clear();
    merge_ranks_.clear();
    special_tokens_.clear();
    ignore_merges_ = false;
    pre_tokenizer_.clear();

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vt = 0;
        if (!r.read_str(key) || !r.read(vt)) { err = "Failed reading KV key"; return false; }

        if (key == "tokenizer.ggml.tokens" && vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (!r.read(et) || !r.read(cnt) || et != 8) { err = "Bad tokens array"; return false; }
            id_to_piece_.resize(static_cast<size_t>(cnt));
            piece_to_id_.reserve(static_cast<size_t>(cnt));
            for (uint64_t j = 0; j < cnt; ++j) {
                if (!r.read_str(id_to_piece_[j])) { err = "Truncated token string"; return false; }
                piece_to_id_[id_to_piece_[j]] = static_cast<int32_t>(j);
                // Capture Qwen special markers like <|im_start|>, <|im_end|>, etc.
                const auto& s = id_to_piece_[j];
                if (s.size() >= 4 && s.rfind("<|", 0) == 0 && s.substr(s.size() - 2) == "|>") {
                    special_tokens_.push_back(s);
                }
            }
        } else if (key == "tokenizer.ggml.merges" && vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (!r.read(et) || !r.read(cnt) || et != 8) { err = "Bad merges array"; return false; }
            merge_ranks_.reserve(static_cast<size_t>(cnt));
            std::string m;
            for (uint64_t j = 0; j < cnt; ++j) {
                if (!r.read_str(m)) { err = "Truncated merge string"; return false; }
                merge_ranks_[m] = static_cast<int32_t>(j);
            }
        } else if (key == "tokenizer.ggml.pre" && vt == 8) {
            if (!r.read_str(pre_tokenizer_)) { err = "Truncated tokenizer.ggml.pre"; return false; }
        } else if (key == "tokenizer.ggml.ignore_merges" && vt == 7) {
            uint8_t v = 0;
            if (!r.read(v)) { err = "Truncated tokenizer.ggml.ignore_merges"; return false; }
            ignore_merges_ = v != 0;
        } else if (key == "tokenizer.ggml.eos_token_id" && (vt == 4 || vt == 5)) {
            uint32_t v = 0; r.read(v); eos_id_ = static_cast<int32_t>(v);
        } else if (key == "tokenizer.ggml.bos_token_id" && (vt == 4 || vt == 5)) {
            uint32_t v = 0; r.read(v);
        } else {
            if (!skip_val(r, vt)) { err = "Failed skipping KV " + key; return false; }
        }
    }

    // Longest special token first for greedy matching
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const std::string& a, const std::string& b) { return a.size() > b.size(); });

    if (id_to_piece_.empty()) {
        err = "No tokenizer.ggml.tokens found in " + target;
        return false;
    }
    return true;
}

std::string BpeTokenizer::gpt2_unicode_to_bytes(const std::string& piece) const {
    const auto& bt = byte_table();
    std::string out;
    out.reserve(piece.size());
    size_t i = 0;
    while (i < piece.size()) {
        unsigned char c = static_cast<unsigned char>(piece[i]);
        size_t len = 1;
        if ((c & 0xE0) == 0xC0) len = 2;
        else if ((c & 0xF0) == 0xE0) len = 3;
        else if ((c & 0xF8) == 0xF0) len = 4;
        if (i + len > piece.size()) len = 1;
        std::string ch = piece.substr(i, len);
        auto it = bt.utf8_to_byte.find(ch);
        if (it != bt.utf8_to_byte.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out += ch;
        }
        i += len;
    }
    return out;
}

std::vector<int32_t> BpeTokenizer::encode(const std::string& text, bool recognize_thinking_tags, bool allow_special) const {
    std::vector<int32_t> ids;
    size_t pos = 0;

    auto encode_bpe_segment = [&](const std::string& chunk) {
        if (chunk.empty()) return;
        // Split into single-character GPT-2 unicode symbols and run BPE merges
        constexpr size_t npos = std::numeric_limits<size_t>::max();
        struct Node {
            std::string piece;
            size_t prev = npos;
            size_t next = npos;
            size_t start = 0;
            uint32_t version = 0;
            bool alive = true;
        };
        struct QueueEntry {
            int32_t rank;
            size_t start;
            size_t left;
            size_t right;
            uint32_t left_version;
            uint32_t right_version;
        };
        struct EarlierEntry {
            bool operator()(const QueueEntry& a, const QueueEntry& b) const {
                if (a.rank != b.rank) return a.rank > b.rank;
                return a.start > b.start;
            }
        };

        const auto& bt = byte_table();
        std::vector<Node> nodes(chunk.size());
        for (size_t i = 0; i < chunk.size(); ++i) {
            Node& node = nodes[i];
            node.piece = bt.byte_to_utf8[static_cast<unsigned char>(chunk[i])];
            node.prev = i == 0 ? npos : i - 1;
            node.next = i + 1 == chunk.size() ? npos : i + 1;
            node.start = i;
        }

        std::priority_queue<QueueEntry, std::vector<QueueEntry>, EarlierEntry> queue;
        auto push_pair = [&](size_t left, size_t right) {
            const Node& l = nodes[left];
            const Node& r = nodes[right];
            std::string key;
            key.reserve(l.piece.size() + r.piece.size() + 1);
            key += l.piece;
            key.push_back(' ');
            key += r.piece;
            auto it = merge_ranks_.find(key);
            if (it == merge_ranks_.end()) return;
            queue.push({it->second, l.start, left, right, l.version, r.version});
        };
        for (size_t i = 0; i + 1 < chunk.size(); ++i) push_pair(i, i + 1);

        while (!queue.empty()) {
            const QueueEntry entry = queue.top();
            queue.pop();
            Node& left = nodes[entry.left];
            Node& right = nodes[entry.right];
            if (!left.alive || !right.alive || left.next != entry.right ||
                left.version != entry.left_version || right.version != entry.right_version) {
                continue;
            }

            const size_t right_next = right.next;
            left.piece += right.piece;
            ++left.version;
            right.alive = false;
            ++right.version;
            left.next = right_next;
            if (right_next != npos) nodes[right_next].prev = entry.left;

            if (left.prev != npos) push_pair(left.prev, entry.left);
            if (right_next != npos) push_pair(entry.left, right_next);
        }

        for (size_t i = 0; i != npos; i = nodes[i].next) {
            auto it = piece_to_id_.find(nodes[i].piece);
            if (it != piece_to_id_.end()) {
                ids.push_back(it->second);
            }
            if (nodes[i].next == npos) break;
        }
    };

    auto encode_plain = [&](const std::string& chunk) {
        if (chunk.empty()) return;
        if (pre_tokenizer_ != "qwen4") {
            encode_bpe_segment(chunk);
            return;
        }
        for (const auto [begin, end] : qwen4_pretoken_spans(chunk)) {
            const std::string piece = chunk.substr(begin, end - begin);
            if (ignore_merges_) {
                const std::string encoded = bytes_to_gpt2_unicode(piece);
                auto it = piece_to_id_.find(encoded);
                if (it == piece_to_id_.end()) it = piece_to_id_.find(piece);
                if (it != piece_to_id_.end()) {
                    ids.push_back(it->second);
                    continue;
                }
                const auto& bt = byte_table();
                for (unsigned char c : piece) {
                    auto byte_it = piece_to_id_.find(bt.byte_to_utf8[c]);
                    if (byte_it != piece_to_id_.end()) ids.push_back(byte_it->second);
                }
                continue;
            }
            encode_bpe_segment(piece);
        }
    };

    // Split around special tokens (e.g. <|im_start|>, <|im_end|>)
    std::string buf;
    while (pos < text.size()) {
        bool matched = false;
        if (allow_special && text[pos] == '<' && pos + 1 < text.size() && text[pos + 1] == '|') {
            for (const auto& sp : special_tokens_) {
                if (text.compare(pos, sp.size(), sp) == 0) {
                    encode_plain(buf);
                    buf.clear();
                    auto it = piece_to_id_.find(sp);
                    if (it != piece_to_id_.end()) ids.push_back(it->second);
                    pos += sp.size();
                    matched = true;
                    break;
                }
            }
        }
        if (allow_special && !matched && recognize_thinking_tags && text[pos] == '<') {
            static const std::string tags[] = {"<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>"};
            for (const auto& tag : tags) {
                if (text.compare(pos, tag.size(), tag) != 0) continue;
                const auto it = piece_to_id_.find(tag);
                if (it == piece_to_id_.end()) continue;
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

std::string BpeTokenizer::decode(int32_t token_id) const {
    if (token_id < 0 || static_cast<size_t>(token_id) >= id_to_piece_.size()) return "";
    const auto& p = id_to_piece_[token_id];
    if (p.size() >= 4 && p.rfind("<|", 0) == 0 && p.substr(p.size() - 2) == "|>") {
        return p;
    }
    return gpt2_unicode_to_bytes(p);
}

std::string BpeTokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) out += decode(id);
    return out;
}

} // namespace uka
