#include "uka/multimodal.hpp"
#include "uka/vision_cpu.hpp"
#include <bit>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace uka;
using namespace uka::mm;
namespace {
void check(bool ok, const char *label) {
    if (!ok)
        throw std::runtime_error(label);
}
template <class F> void rejects(F f) {
    try {
        f();
    } catch (const std::invalid_argument &) {
        return;
    }
    throw std::runtime_error("invalid input accepted");
}

struct Fixture final : Encoder {
    int loads = 0, releases = 0;
    bool bad = false, fail_load = false;
    void load() override {
        ++loads;
        if (fail_load)
            throw std::invalid_argument("failed upload");
    }
    void release() noexcept override { ++releases; }
    std::vector<float> encode(const Patches &p) override {
        check(loads == releases + 1, "encoding without loaded weights");
        if (bad)
            return {};
        std::vector<float> result;
        for (int i = 0; i < p.tokens(); ++i) {
            result.push_back(float(i));
            result.push_back(p.pixels.front());
        }
        return result;
    }
};

// Tiny towers exercise learned patch, attention, shuffle and projection.
Linear identity(int in, int out) {
    Linear layer{out, std::vector<float>(in * out), {}};
    for (int i = 0; i < std::min(in, out); ++i)
        layer.weight[i * in + i] = 1;
    return layer;
}
void tower_test(Adapter a) {
    bool pix = a.model == Model::Pixtral;
    a.patch = 1;
    a.mean.fill(0);
    a.stddev.fill(1);
    bool compact = false, duplicate = false;
    CpuEncoder cpu([&] {
        auto t = std::make_unique<Tower>();
        t->model = a.model;
        t->heads = 1;
        t->patch = identity(3 * a.temporal, 4);
        if (!pix)
            t->patch.weight[3 * 6 + 3] = 0;
        if (compact) {
            for (float x : t->patch.weight)
                t->patch.bf16.push_back(uint16_t(std::bit_cast<uint32_t>(x) >> 16));
            if (!duplicate)
                t->patch.weight.clear();
        }
        t->position_side = 2;
        t->positions.resize(16);
        Block b;
        b.q = b.k = b.v = b.output = b.up = b.gate = b.down = identity(4, 4);
        b.window = pix ? 0 : 2;
        t->layers.push_back(std::move(b));
        t->merger = identity(16, 4);
        t->fc1 = identity(pix ? 4 : 16, 2);
        t->fc2 = t->projection = identity(2, 2);
        return t;
    });
    Media image{Kind::Image, 2, 2, 0, {255, 0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0}};
    std::vector<Part> parts{image};
    auto prompt = prepare(parts, a, cpu, 2);
    auto &values = prompt.injections.at(0).embeds;
    check(values.size() == 2 && values[0] > 0 && values[0] == values[1], "CPU vision merge");
    if (!pix)
        check(std::abs(values.front() - 1) < .0001f, "Glimmer perception norm");
    rejects([&] { cpu.encode(preprocess(image, a)); });
    compact = true;
    check(prepare(parts, a, cpu, 2).injections.at(0).embeds == values, "BF16 patch coefficients");
    duplicate = true;
    rejects([&] { prepare(parts, a, cpu, 2); });
    compact = duplicate = false;
    if (!pix) {
        image.kind = Kind::Video;
        image.fps = 2;
        image.rgb.resize(36, 0);
        parts = {image};
        auto clip = prepare(parts, a, cpu, 2, {}, [](auto) { return Tokens{42}; });
        check(clip.injections.size() == 2 && clip.injections[0].embeds == values &&
                  clip.injections[1].embeds == std::vector<float>({0, 0}),
              "per-frame attention isolation");
    }
}

void run() {
    tower_test(pixtral());
    tower_test(glimmer());
    Fixture enc;
    std::vector<Part> parts{Tokens{1, 2}};
    auto text = prepare(parts, qwen(), enc, 2);
    check(text.ids == Tokens{1, 2} && !enc.loads && !enc.releases, "text-only loaded weights");
    std::string ppm = "P6\n# RGB\n1 1\n255\n\n #";
    auto image = decode({reinterpret_cast<const uint8_t *>(ppm.data()), ppm.size()});
    check(image.rgb == std::vector<uint8_t>{10, 32, 35}, "PPM payload whitespace");
    std::string y4m = "YUV4MPEG2 W2 H2 F4:1 Ip C420\n";
    for (int l : {16, 30, 235, 50, 16})
        y4m += "FRAME\n" + std::string(4, char(l)) + std::string(2, char(128));
    auto bytes = std::span(reinterpret_cast<const uint8_t *>(y4m.data()), y4m.size());
    auto video = decode(bytes);
    rejects([&] { decode(bytes.first(bytes.size() - 1)); });
    rejects([&] { decode(bytes.first(0)); });
    auto q = qwen();
    q.patch = 1;
    q.merge = 1;
    Options opt{.fps = 2};
    auto v = preprocess(video, q, opt);
    check(v.groups == 2 && v.tokens() == 8 && v.timestamps == std::vector<double>{0, 1}, "temporal sampling");
    check(v.pixels.size() == 48 && v.pixels[0] == -1 && v.pixels[1] == 1 && v.pixels[24] == -1 &&
              v.pixels[25] == -1,
          "temporal projection input and padding");
    auto g = glimmer();
    g.patch = 1;
    auto gv = preprocess(video, g, opt);
    check(gv.tokens() == 2 && gv.pixels[1] == -1 && gv.pixels[3] == 1, "Glimmer TC layout");
    parts = {Tokens{1}, image, Tokens{2}, video, Tokens{3}};
    auto p = prepare(parts, q, enc, 2, opt);
    check(enc.loads == 1 && enc.releases == 1, "one lease per mixed request");
    check(p.ids == Tokens{1, q.image_start, q.image_pad, q.image_end, 2, q.video_start, q.video_pad,
                          q.video_pad, q.video_pad, q.video_pad, q.video_pad, q.video_pad, q.video_pad,
                          q.video_pad, q.video_end, 3},
          "order");
    check(p.positions.size() == p.ids.size() && p.positions[6] == Position3D{6, 6, 6} &&
              p.positions[9] == Position3D{6, 7, 7} && p.positions[10] == Position3D{7, 6, 6} &&
              p.positions[14] == Position3D{8, 8, 8} && p.decode_position(1) == Position3D{11, 11, 11},
          "M-RoPE");
    check(valid_injections(p.injections, p.ids.size(), 2) && !valid_injections(p.injections, p.ids.size(), 3),
          "shape");
    int calls = 0;
    check(visit_injections(p.injections, 9, 2, 2,
                           [&](int start, auto data, auto pos) {
                               ++calls;
                               return !start && data.size() == 4 && data[0] == 3 && data[2] == 4 &&
                                      pos[1] == p.positions[10];
                           }) &&
              calls == 1,
          "chunk crossing temporal boundary");
    std::array<float, 6> chunk{-3, -3, -3, -3, -3, -3};
    auto coords = inject_cpu(p, 13, 2, chunk);
    check(chunk[0] == 7 && chunk[2] == -3 && chunk[4] == -3 && coords[1] == Position3D{8, 8, 8},
          "chunk to text");
    std::array<float, 6> head{1, 1, 1, 0, 0, 0};
    std::array<float, 3> freq{1, 1, 1};
    std::array<uint8_t, 3> axes{0, 1, 2};
    rotate_cpu(head, p.positions[10], freq, axes);
    check(head[0] == std::cos(7.f) && head[1] == std::cos(6.f) && head[5] == std::sin(6.f), "rotary axes");
    axes[1] = 3;
    rejects([&] { rotate_cpu(head, p.positions[10], freq, axes); });
    rejects([&] { inject_cpu(p, 14, 2, chunk); });
    q.tokens_per_second = 5;
    check(prepare(parts, q, enc, 2, opt).positions[10].t == 11, "time-scaled M-RoPE");
    parts = {video};
    auto gp = prepare(parts, g, enc, 2, opt, [](std::string_view stamp) {
        if (stamp == "Time: 0.0s")
            return Tokens{8};
        check(stamp == "Time: 1.0s", "timestamp");
        return Tokens{9};
    });
    check(gp.ids == Tokens{200082, 8, 200091, 200087, 9, 200091, 200083},
          "Glimmer timestamps and separators");
    rejects([&] { prepare(parts, pixtral(), enc, 2); });
    rejects([&] { prepare(parts, g, enc, 2); });
    rejects([&] { preprocess(video, q, {.max_frames = 2}); });
    rejects([&] { preprocess(video, q, {.fps = -1}); });
    rejects([&] { preprocess(video, q, {.max_tokens = 3}); });
    Media still{Kind::Image, 56, 56, 0, std::vector<uint8_t>(56 * 56 * 3, 255)};
    parts = {still};
    auto pix = prepare(parts, pixtral(), enc, 2);
    check(pix.ids == Tokens{10, 10, 12, 10, 10, 13} && pix.injections.size() == 2 &&
              pix.injections[1].embeds[0] == 2,
          "Pixtral row split");
    check(prepare(parts, glimmer(), enc, 2).ids == Tokens{200080, 200092, 200092, 200092, 200092, 200081},
          "Glimmer image");
    rejects([&] { prepare(parts, pixtral(), enc, 2, {.max_tokens = 5}); });
    enc.bad = true;
    rejects([&] { prepare(parts, q, enc, 2); });
    enc.fail_load = true;
    rejects([&] { prepare(parts, q, enc, 2); });
    check(enc.loads == enc.releases, "failed request leaked weights");
}
} // namespace
int main() {
    try {
        run();
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
