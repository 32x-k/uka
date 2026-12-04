#include "uka/translate.hpp"

#include <cstdio>
#include <string>

namespace {

int failures = 0;

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        ++failures;
    }
}

} // namespace

int main() {
    using namespace uka;

    check(text_has_japanese("これは日本語です"), "CJK detection");
    check(text_has_japanese("カタカナ"), "kana detection");
    check(!text_has_japanese("plain English 123"), "English is not Japanese");
    check(text_has_latin("plain English"), "Latin detection");
    check(!text_has_latin("記号だけ"), "Japanese has no Latin letters");

    const std::string input =
        "説明して\n"
        "```python\n"
        "print(\"x\")\n"
        "```\n"
        "See `a.b` and https://example.com/x.y now.\n";
    const auto segments = split_markup_segments(input, false);
    std::string joined;
    bool saw_fence = false;
    bool saw_inline = false;
    bool saw_url = false;
    for (const auto& segment : segments) {
        joined += segment.text;
        saw_fence = saw_fence || segment.kind == MarkupSegmentKind::FencedCode;
        saw_inline = saw_inline || segment.kind == MarkupSegmentKind::InlineCode;
        saw_url = saw_url || segment.kind == MarkupSegmentKind::Url;
    }
    check(joined == input, "markup segmentation is byte preserving");
    check(saw_fence, "fenced code segment detected");
    check(saw_inline, "inline code segment detected");
    check(saw_url, "URL segment detected");

    const std::string thought = "<think>secret plan</think>answer";
    const auto protected_think = split_markup_segments(thought, false);
    check(protected_think.size() == 2 &&
          protected_think[0].kind == MarkupSegmentKind::Think &&
          protected_think[0].text == "<think>secret plan</think>",
          "disabled think translation protects the whole block");
    const auto translated_think = split_markup_segments(thought, true);
    check(translated_think.size() == 4 &&
          translated_think[0].text == "<think>" &&
          translated_think[1].kind == MarkupSegmentKind::Prose &&
          translated_think[1].text == "secret plan" &&
          translated_think[2].text == "</think>" &&
          translated_think[3].kind == MarkupSegmentKind::Prose,
          "enabled think translation protects only tags");

    {
        StreamingTranslator fence_stream;
        const std::string fence = "```python\nprint(1)\n```\n";
        const std::string emitted = fence_stream.feed(fence) + fence_stream.finish();
        check(emitted == fence, "streaming fenced code passes through byte-for-byte");
    }
    {
        StreamingTranslator think_stream;
        const std::string thought = "<think>abc</think>";
        const std::string emitted = think_stream.feed(thought) + think_stream.finish();
        check(emitted == thought, "streaming raw think block passes through byte-for-byte");
    }

    if (failures == 0) std::puts("PASS translate markup and language tests");
    return failures == 0 ? 0 : 1;
}
