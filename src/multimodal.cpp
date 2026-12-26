#include "uka/multimodal.hpp"
#include <cmath>
#include <format>
#include <stdexcept>

namespace uka::mm {
Adapter pixtral() {
    return {Model::Pixtral,
            14,
            1,
            2,
            -1,
            10,
            13,
            -1,
            -1,
            -1,
            12,
            1540,
            {.48145466f, .4578275f, .40821073f},
            {.26862954f, .26130258f, .27577711f}};
}
Adapter glimmer() {
    return {Model::Glimmer, 14, 2, 2, 200080, 200092, 200081, 200082, 200091, 200083, 200087};
}
Adapter qwen() {
    // uka Flash tokenizer and patch geometry. Use checkpoint IDs for other variants.
    return {Model::Qwen, 16, 2, 2, 248053, 248056, 248054, 248053, 248057, 248054, -1};
}

namespace {
constexpr int limit = std::numeric_limits<int>::max();
void require(bool ok, const char *reason) {
    if (!ok)
        throw std::invalid_argument(reason);
}
size_t product(std::initializer_list<size_t> counts) {
    size_t n = 1;
    for (size_t count : counts) {
        require(count && count <= std::numeric_limits<size_t>::max() / n, "invalid tensor extent");
        n *= count;
    }
    return n;
}
std::pair<int, int> grid(const Media &m, const Adapter &a, Options opt) {
    int unit = a.patch * a.merge;
    double h = double(m.height) / unit, w = double(m.width) / unit;
    if (a.max_side) {
        require(a.max_side >= unit, "max_side smaller than one merged patch");
        double scale = std::min(1., (a.max_side / unit) / std::max(h, w));
        h *= scale;
        w *= scale;
    }
    if (opt.max_frame_tokens && h * w > opt.max_frame_tokens) {
        double scale = std::sqrt(opt.max_frame_tokens / (h * w));
        h *= scale;
        w *= scale;
    }
    auto cells = [&](double x) {
        return std::max(1, int(a.model == Model::Pixtral ? std::ceil(x) : std::round(x)));
    };
    int rows = cells(h), cols = cells(w);
    if (a.model == Model::Glimmer) {
        double error = std::numeric_limits<double>::infinity();
        for (int r : {int(std::floor(h)), int(std::ceil(h))})
            for (int c : {int(std::floor(w)), int(std::ceil(w))}) {
                if (!r || !c || (opt.max_frame_tokens && r > opt.max_frame_tokens / c))
                    continue;
                double e = std::abs(double(r) / c - double(m.height) / m.width);
                if (e < error) {
                    rows = r;
                    cols = c;
                    error = e;
                }
            }
    }
    if (opt.max_frame_tokens && rows > opt.max_frame_tokens / cols) {
        if (rows >= cols)
            rows = std::max(1, opt.max_frame_tokens / cols);
        cols = std::min(cols, opt.max_frame_tokens / rows);
    }
    require(rows <= limit / unit && cols <= limit / unit, "resized image is too large");
    return {rows, cols};
}
} // namespace

Patches preprocess(const Media &m, const Adapter &a, Options opt) {
    require(m.width > 0 && m.height > 0 && !m.rgb.empty(), "empty media");
    require(a.patch > 0 && a.temporal > 0 && a.merge > 0 && a.patch <= limit / a.merge && a.max_side >= 0 &&
                opt.max_frames >= 0 && opt.max_tokens > 0 && opt.max_frame_tokens >= 0,
            "invalid patch geometry or limits");
    require(std::isfinite(opt.fps) && opt.fps >= 0 && std::isfinite(a.tokens_per_second) &&
                a.tokens_per_second >= 0,
            "invalid sampling rate");
    for (int c = 0; c < 3; ++c)
        require(std::isfinite(a.mean[c]) && std::isfinite(a.stddev[c]) && a.stddev[c] > 0,
                "invalid RGB normalization");
    const size_t stride = size_t(m.width) * m.height * 3;
    const size_t frames = m.rgb.size() / stride;
    require(m.rgb.size() % stride == 0 && frames <= limit, "incorrect RGB byte count");
    const bool video = m.kind == Kind::Video;
    require(!video || a.model != Model::Pixtral, "Pixtral requires a still image");
    require(video ? std::isfinite(m.fps) && m.fps > 0 : frames == 1, "invalid frame count or fps");
    const double rate = video && opt.fps ? std::min(opt.fps, m.fps) : m.fps;
    std::vector<size_t> selected;
    for (size_t i = 0; i < frames; ++i) {
        if (i && double(i) * rate < double(selected.size()) * m.fps)
            continue;
        require(!opt.max_frames || selected.size() < size_t(opt.max_frames), "frame budget exceeded");
        selected.push_back(i);
    }
    int groups = 1 + int((selected.size() - 1) / a.temporal);
    auto [rows, cols] = grid(m, a, opt);
    require(rows <= opt.max_tokens / groups / cols, "visual token budget exceeded");
    const int gh = rows * a.merge, gw = cols * a.merge, H = gh * a.patch, W = gw * a.patch;
    Patches out{a.model, m.kind, groups, gh, gw, a.patch, a.temporal, a.merge, {}, {}};
    out.pixels.reserve(product({size_t(groups), size_t(a.temporal), size_t(H), size_t(W), 3}));
    const int block = a.model == Model::Qwen ? a.merge : 1;
    for (int g = 0; g < groups; ++g) {
        const size_t first = size_t(g) * a.temporal;
        out.timestamps.push_back(video ? selected[first] / m.fps : 0);
        for (int by = 0; by < gh; by += block)
            for (int bx = 0; bx < gw; bx += block)
                for (int dy = 0; dy < block; ++dy)
                    for (int dx = 0; dx < block; ++dx)
                        for (int64_t plane = 0; plane < 3LL * a.temporal; ++plane) {
                            // Glimmer flattens T,C,Y,X in raster order. Qwen flattens
                            // C,T,Y,X inside spatial merge blocks.
                            int t = a.model == Model::Glimmer ? plane / 3 : plane % a.temporal;
                            int c = a.model == Model::Glimmer ? plane % 3 : plane / a.temporal;
                            size_t index = selected[std::min(first + t, selected.size() - 1)];
                            auto pixel = [&](int y, int x) {
                                return float(m.rgb[index * stride + (size_t(y) * m.width + x) * 3 + c]);
                            };
                            for (int y = 0; y < a.patch; ++y)
                                for (int x = 0; x < a.patch; ++x) {
                                    double fy = std::clamp(((by + dy) * a.patch + y + .5) * m.height / H - .5,
                                                           0., m.height - 1.);
                                    double fx = std::clamp(((bx + dx) * a.patch + x + .5) * m.width / W - .5,
                                                           0., m.width - 1.);
                                    int y0 = int(fy), x0 = int(fx), y1 = std::min(y0 + 1, m.height - 1),
                                        x1 = std::min(x0 + 1, m.width - 1);
                                    float v =
                                        std::lerp(std::lerp(pixel(y0, x0), pixel(y0, x1), float(fx - x0)),
                                                  std::lerp(pixel(y1, x0), pixel(y1, x1), float(fx - x0)),
                                                  float(fy - y0));
                                    out.pixels.push_back((v / 255.f - a.mean[c]) / a.stddev[c]);
                                }
                        }
    }
    return out;
}

Position3D Prompt::decode_position(int generated) const {
    require(generated >= 0 && next_position <= limit - generated, "position overflow");
    int p = next_position + generated;
    return {p, p, p};
}

Prompt prepare(std::span<const Part> parts, const Adapter &a, Encoder &encoder, int hidden, Options opt,
               const TimestampTokenizer &tokenize) {
    require(hidden > 0 && opt.max_tokens > 0, "invalid hidden width or context");
    struct Lease {
        Encoder &encoder;
        bool active = false;
        ~Lease() {
            if (active)
                encoder.release();
        }
    } lease{encoder};
    Prompt out;
    auto text = [&](int id) {
        require(id >= 0 && out.ids.size() < size_t(opt.max_tokens) && out.next_position < limit,
                "invalid token or prompt exceeds context");
        out.ids.push_back(id);
        out.positions.push_back(out.decode_position(0));
        ++out.next_position;
    };
    for (const auto &part : parts) {
        if (auto ids = std::get_if<Tokens>(&part)) {
            for (int id : *ids)
                text(id);
            continue;
        }
        auto remaining = opt;
        remaining.max_tokens -= int(out.ids.size());
        auto patches = preprocess(std::get<Media>(part), a, remaining);
        bool video = patches.kind == Kind::Video;
        int h = patches.height / a.merge, w = patches.width / a.merge;
        int pad = video ? a.video_pad : a.image_pad;
        require(pad >= 0, "missing media pad token");
        size_t begin = out.injections.size();
        auto rows = [&](int count) {
            require(count <= opt.max_tokens - int(out.ids.size()), "prompt exceeds context");
            out.injections.push_back({int(out.ids.size()), count, {}, {}});
            out.ids.insert(out.ids.end(), count, pad);
        };
        if (a.model != Model::Pixtral)
            text(video ? a.video_start : a.image_start);
        if (a.model == Model::Qwen) {
            rows(patches.tokens());
            const int base = out.next_position;
            for (int g = 0; g < patches.groups; ++g) {
                double time = a.tokens_per_second ? patches.timestamps[g] * a.tokens_per_second : g;
                require(time >= 0 && std::max({time, double(h - 1), double(w - 1)}) < limit - base,
                        "M-RoPE position overflow");
                for (int y = 0; y < h; ++y)
                    for (int x = 0; x < w; ++x)
                        out.positions.push_back({base + int(time), base + y, base + x});
                out.next_position = base + std::max({int(time) + 1, h, w});
            }
            text(video ? a.video_end : a.image_end);
        } else {
            const bool pix = a.model == Model::Pixtral;
            int blocks = pix ? h : patches.groups;
            for (int b = 0; b < blocks; ++b) {
                if (video) {
                    require(bool(tokenize), "missing Glimmer timestamp tokenizer");
                    auto stamp = tokenize(std::format("Time: {:.1f}s", patches.timestamps[b]));
                    require(!stamp.empty(), "empty timestamp");
                    for (int id : stamp)
                        text(id);
                }
                int count = pix ? w : h * w;
                rows(count);
                for (int i = 0; i < count; ++i) {
                    require(out.next_position < limit, "position overflow");
                    out.positions.push_back(out.decode_position(0));
                    ++out.next_position;
                }
                text(b + 1 < blocks ? a.separator : (video ? a.video_end : a.image_end));
            }
        }
        if (!lease.active) {
            lease.active = true;
            encoder.load();
        }
        auto features = encoder.encode(patches);
        require(features.size() == size_t(patches.tokens()) * hidden, "encoder returned wrong shape");
        size_t cursor = 0;
        for (size_t j = begin; j < out.injections.size(); ++j) {
            auto &inj = out.injections[j];
            auto pos = out.positions.begin() + inj.start_pos;
            inj.positions.assign(pos, pos + inj.n_tokens);
            size_t n = size_t(inj.n_tokens) * hidden;
            if (n == features.size())
                inj.embeds = std::move(features);
            else
                inj.embeds.assign(features.begin() + cursor, features.begin() + cursor + n);
            cursor += n;
        }
    }
    return out;
}
} // namespace uka::mm
