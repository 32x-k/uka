#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace uka {

class BpeTokenizer {
public:
    bool load_from_gguf(const std::string& gguf_path, std::string& err);

    std::vector<int32_t> encode(const std::string& text) const;
    std::string decode(int32_t token_id) const;
    std::string decode(const std::vector<int32_t>& ids) const;

    uint32_t vocab_size() const { return static_cast<uint32_t>(id_to_piece_.size()); }
    int32_t eos_id() const { return eos_id_; }
    int32_t bos_id() const { return bos_id_; }

private:
    std::vector<std::string> id_to_piece_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::unordered_map<std::string, int32_t> merge_ranks_;
    std::vector<std::string> special_tokens_;
    int32_t eos_id_ = 248046;
    int32_t bos_id_ = 248044;

    std::string bytes_to_gpt2_unicode(const std::string& bytes) const;
    std::string gpt2_unicode_to_bytes(const std::string& piece) const;
};

} // namespace uka
