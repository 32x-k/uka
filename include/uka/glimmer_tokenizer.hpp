#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

// Byte-level BPE tokenizer for the Muse Glimmer 1.5 `tokenizer.json`.
//
// The model ships a HuggingFace tokenizers file (BPE + ByteLevel + a GPT-4
// style `Split` pre-tokenizer + 2048 added special tokens).  This loader reads
// that file directly so the runner and the HTTP server agree with the official
// tokenizer instead of relying on a converted side file.
namespace uka::glimmer {

class GlimmerTokenizer {
public:
    // Loads `tokenizer.json`. On failure returns false and fills `error`.
    bool load(const std::string& path, std::string& error);

    bool loaded() const { return !id_to_piece_.empty(); }
    int64_t vocab_size() const { return static_cast<int64_t>(id_to_piece_.size()); }
    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }

    bool is_special(int32_t id) const;
    bool is_added(int32_t id) const;

    // Encodes text, recognising added special tokens verbatim.  The
    // post-processor (BOS insertion) is intentionally not applied here: the
    // caller decides whether a prompt already carries its own BOS.
    std::vector<int32_t> encode(std::string_view text) const;

    // Decodes ids to UTF-8.  `skip_special` drops added special tokens.
    std::string decode(std::span<const int32_t> ids, bool skip_special = true) const;
    std::string decode_token(int32_t id, bool skip_special = true) const;

    // Maps one token to its raw byte string (byte-level decoder, no special
    // handling).  Useful for streaming UTF-8 without splitting a codepoint.
    bool token_bytes(int32_t id, std::string& out) const;

private:
    std::vector<int32_t> encode_plain(std::string_view text) const;
    void bpe_segment(std::string_view piece, std::vector<int32_t>& ids) const;

    std::vector<std::string> id_to_piece_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    // Merge ranks keyed by `left + '\0' + right`.
    std::unordered_map<std::string, int32_t> merge_ranks_;
    std::vector<std::string> special_texts_; // longest first
    std::unordered_map<std::string, int32_t> special_ids_;
    std::vector<uint8_t> special_flags_;
    int32_t bos_id_ = 200000;
    int32_t eos_id_ = 200001;
};

} // namespace uka::glimmer
