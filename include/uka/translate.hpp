#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace uka {

struct TranslateConfig {
    std::string url;
    std::string model = "plamo-2-translate";
    std::string endpoint = "/v1/chat/completions";
    bool translate_think = false;
    int timeout_ms = 10000;

    bool enabled() const { return !url.empty(); }
};

enum class TranslationDirection {
    JapaneseToEnglish,
    EnglishToJapanese,
};

enum class MarkupSegmentKind {
    Prose,
    FencedCode,
    InlineCode,
    Url,
    Think,
};

struct MarkupSegment {
    MarkupSegmentKind kind = MarkupSegmentKind::Prose;
    std::string text;

    bool protected_text() const { return kind != MarkupSegmentKind::Prose; }
};

TranslateConfig translate_config_from_env();
bool text_has_japanese(std::string_view text);
bool text_has_latin(std::string_view text);
std::vector<MarkupSegment> split_markup_segments(const std::string& text, bool translate_think);

class TranslateClient {
public:
    explicit TranslateClient(TranslateConfig cfg = {});

    bool translate(const std::string& text, TranslationDirection direction,
                   std::string& out, std::string& err) const;

private:
    TranslateConfig cfg_;
};

class Translator {
public:
    explicit Translator(TranslateConfig cfg = {});

    bool translate_markup(const std::string& text, TranslationDirection direction,
                          std::string& out, std::string& err,
                          bool* used_translation = nullptr) const;

private:
    TranslateConfig cfg_;
    TranslateClient client_;
};

class StreamingTranslator {
public:
    explicit StreamingTranslator(TranslateConfig cfg = {});

    std::string feed(const std::string& piece);
    std::string finish();
    bool failed() const { return failed_; }

private:
    enum class State { Normal, ThinkRaw, ThinkTranslate, Fence };

    TranslateConfig cfg_;
    Translator translator_;
    State state_ = State::Normal;
    State fence_return_state_ = State::Normal;
    std::string buf_;
    bool buf_line_start_ = true;
    std::string fence_line_;
    char fence_char_ = '`';
    size_t fence_len_ = 0;
    std::string think_raw_buf_;
    bool failed_ = false;
    bool error_reported_ = false;

    std::string consume_fence_input(const std::string& input, std::string& out);
    std::string consume_think_raw_input(const std::string& input, std::string& out);
    void process_buffer(std::string& out, bool final);
    void flush_prose(const std::string& unit, std::string& out);
};

} // namespace uka
