#include "uka/tokenizer.hpp"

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

std::vector<int32_t> BpeTokenizer::encode(const std::string& text, bool recognize_thinking_tags) const {
    std::vector<int32_t> ids;
    size_t pos = 0;

    auto encode_plain = [&](const std::string& chunk) {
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

    // Split around special tokens (e.g. <|im_start|>, <|im_end|>)
    std::string buf;
    while (pos < text.size()) {
        bool matched = false;
        if (text[pos] == '<' && pos + 1 < text.size() && text[pos + 1] == '|') {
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
        if (!matched && recognize_thinking_tags && text[pos] == '<') {
            static const std::string tags[] = {"<think>", "</think>"};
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
