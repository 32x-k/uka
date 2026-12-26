#include "uka/multimodal.hpp"
#include <charconv>
#include <stdexcept>
#include <string>

namespace uka::mm {
namespace {
int positive(std::string_view s) {
    int n = 0;
    auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (ec != std::errc{} || p != s.data() + s.size() || n <= 0)
        throw std::invalid_argument("invalid media dimension or rate");
    return n;
}
std::string_view word(std::string_view &s) {
    auto i = s.find_first_of(" \r\n\t");
    auto token = s.substr(0, i);
    s.remove_prefix(i == s.npos ? s.size() : i + 1);
    return token;
}
} // namespace
Media decode(std::span<const uint8_t> bytes) {
    if (bytes.empty())
        throw std::invalid_argument("empty media");
    std::string_view s(reinterpret_cast<const char *>(bytes.data()), bytes.size());
    if (s.starts_with("P6")) {
        auto next = [&] {
            for (;;) {
                auto i = s.find_first_not_of(" \t\r\n");
                if (i == s.npos)
                    throw std::invalid_argument("truncated PPM");
                s.remove_prefix(i);
                if (!s.starts_with('#'))
                    return word(s);
                if (s.find('\n') == s.npos)
                    throw std::invalid_argument("bad PPM comment");
                s.remove_prefix(s.find('\n') + 1);
            }
        };
        if (next() != "P6")
            throw std::invalid_argument("invalid PPM magic");
        int w = positive(next()), h = positive(next());
        if (next() != "255" || s.size() != size_t(w) * h * 3)
            throw std::invalid_argument("invalid RGB8 PPM");
        return {Kind::Image, w, h, 0, {s.begin(), s.end()}};
    }
    auto line = [&] {
        auto n = s.find('\n');
        if (n == s.npos)
            throw std::invalid_argument("truncated video header");
        auto l = s.substr(0, n);
        s.remove_prefix(n + 1);
        return l;
    };
    auto header = line();
    if (word(header) != "YUV4MPEG2")
        throw std::invalid_argument("unsupported media format");
    Media out{Kind::Video, 0, 0, 0, {}};
    int sub = 2;
    while (!header.empty()) {
        auto token = word(header);
        if (token.empty())
            continue;
        auto v = token.substr(1);
        switch (token.front()) {
        case 'W':
            out.width = positive(v);
            break;
        case 'H':
            out.height = positive(v);
            break;
        case 'F': {
            auto split = v.find(':');
            if (split == v.npos)
                throw std::invalid_argument("missing video fps denominator");
            out.fps = double(positive(v.substr(0, split))) / positive(v.substr(split + 1));
            break;
        }
        case 'I':
            if (v != "p")
                throw std::invalid_argument("expected progressive video");
            break;
        case 'C':
            if (v == "444")
                sub = 1;
            else if (v != "420" && v != "420jpeg" && v != "420mpeg2")
                throw std::invalid_argument("unsupported video chroma format");
            break;
        case 'X':
            if (v == "COLORRANGE=FULL")
                throw std::invalid_argument("expected limited range video");
            break;
        }
    }
    const int w = out.width, h = out.height;
    if (!w || !h || !out.fps || w % sub || h % sub || s.empty())
        throw std::invalid_argument("invalid video geometry, fps or frame count");
    const size_t n = size_t(w) * h, c = n / sub / sub;
    while (!s.empty()) {
        auto marker = line();
        if (word(marker) != "FRAME" || s.size() < n + 2 * c)
            throw std::invalid_argument("invalid video frame");
        auto p = reinterpret_cast<const uint8_t *>(s.data());
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                size_t i = size_t(y / sub) * (w / sub) + x / sub;
                int l = 298 * (p[size_t(y) * w + x] - 16), u = p[n + i] - 128, v = p[n + c + i] - 128;
                for (int value : {l + 409 * v, l - 100 * u - 208 * v, l + 516 * u})
                    out.rgb.push_back(std::clamp((value + 128) >> 8, 0, 255));
            }
        s.remove_prefix(n + 2 * c);
    }
    return out;
}
} // namespace uka::mm
