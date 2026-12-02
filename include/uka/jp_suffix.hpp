#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace uka {

// Compact lexical table used only as a low-priority draft hint for A4B. The
// entries are Japanese function morphemes, auxiliary endings and closing
// punctuation whose usefulness does not depend on a topical/content word.
// Matching is intentionally exact: broad kana substring matching picks up too
// much ordinary lexical material and was empirically the failure mode of the
// older long-suffix retrieval path.
inline bool jp_suffix_piece_match(std::string piece) {
    while (!piece.empty() && piece.front() == ' ') piece.erase(piece.begin());
    if (piece.empty()) return false;
    static const std::unordered_set<std::string_view> kPieces = {
        // sentence/phrase punctuation and closers
        "。", "、", "・", "ー", "！", "？", "…", "」", "』", "）",
        // particles and short case-marker combinations
        "は", "が", "を", "に", "へ", "で", "の", "と", "も", "や", "か", "な",
        "ね", "よ", "ぞ", "ぜ", "わ", "さ", "から", "まで", "より", "ほど", "だけ",
        "しか", "など", "って", "でも", "とは", "には", "では", "への", "のは", "のが",
        "のを", "とも", "かも", "かな", "かね",
        // copula / polite forms
        "だ", "です", "です。", "ですが", "でした", "でした。", "でしょう", "でしょうか",
        "である", "である。", "ます", "ます。", "ました", "ました。", "ません",
        "ません。", "ませんでした", "ましょう", "ましょう。",
        // frequent auxiliaries and endings
        "する", "した", "して", "している", "しています", "していた", "いる", "います",
        "いた", "ある", "あります", "あった", "なる", "なります", "なった", "れる",
        "られる", "できる", "ない", "なかった", "なければ", "なく", "ず", "たい",
        "たかった", "そうだ", "ようだ", "みたいだ", "らしい", "べきだ", "はずだ",
        "ことだ", "ものだ", "わけだ", "だけど", "けど", "けれど", "ください",
        "ください。", "て", "ては", "ても", "てください", "ている", "ています",
        "ていた", "ておく", "てみる", "ていく", "てくる", "てしまう",
    };
    return kPieces.count(std::string_view(piece)) != 0;
}

// Scan tokenizer ids in ascending order and collect pieces that exactly match
// the suffix table. Ascending BPE id order acts as a stable, cheap frequency
// prior; max_tokens keeps the hot-path scan bounded. Ids at or above
// first_special_id are control/special tokens and are never included.
template <typename Decode>
inline std::vector<int32_t> collect_jp_suffix_token_ids(uint32_t vocab_size, Decode&& decode,
                                                        int32_t max_tokens = 128,
                                                        uint32_t first_special_id = 248000) {
    std::vector<int32_t> out;
    if (max_tokens <= 0) return out;
    out.reserve(static_cast<size_t>(max_tokens));
    const uint32_t end = vocab_size < first_special_id ? vocab_size : first_special_id;
    for (uint32_t id = 0; id < end && out.size() < static_cast<size_t>(max_tokens); ++id) {
        if (jp_suffix_piece_match(decode(static_cast<int32_t>(id))))
            out.push_back(static_cast<int32_t>(id));
    }
    return out;
}

} // namespace uka
