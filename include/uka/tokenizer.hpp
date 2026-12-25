#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace uka {

namespace mix { struct MixVocab; }

class BpeTokenizer {
public:
    bool load_from_mix(const mix::MixVocab& vocab, std::string& err);
    bool load_from_gguf(const std::string& gguf_path, std::string& err);

    std::vector<int32_t> encode(const std::string& text, bool recognize_thinking_tags = false, bool allow_special = true) const;
    std::string decode(int32_t token_id) const;
    std::string decode(const std::vector<int32_t>& ids) const;

    uint32_t vocab_size() const { return static_cast<uint32_t>(id_to_piece_.size()); }
    int32_t eos_id() const { return eos_id_; }

private:
    std::vector<std::string> id_to_piece_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::unordered_map<std::string, int32_t> merge_ranks_;
    std::vector<std::string> special_tokens_;
    int32_t eos_id_ = 248046;
    bool ignore_merges_ = false;
    std::string pre_tokenizer_;

    std::string gpt2_unicode_to_bytes(const std::string& piece) const;
};

} // namespace uka
