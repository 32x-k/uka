#pragma once
#include "uka/vision_injection.hpp"
#include <array>
#include <functional>
#include <limits>
#include <string_view>
#include <variant>

namespace uka::mm {
using Tokens = std::vector<int32_t>;
enum class Kind { Image, Video };
struct Media {
    Kind kind;
    int width, height;
    double fps;               // source frames/s, zero for a still
    std::vector<uint8_t> rgb; // contiguous [frame, height, width, RGB]
};

// Native P6 PPM or progressive YUV4MPEG2 C420/C444 (limited range BT.601).
Media decode(std::span<const uint8_t> bytes);
struct Options {
    double fps = 0;     // zero preserves all source frames
    int max_frames = 0; // optional rejection threshold, never truncate
    int max_tokens = std::numeric_limits<int>::max();
    int max_frame_tokens = 0; // optional resize budget after merging
};

enum class Model { Pixtral, Glimmer, Qwen };
struct Adapter {
    Model model;
    int patch, temporal, merge;
    int image_start, image_pad, image_end;
    int video_start, video_pad, video_end;
    int separator;
    int max_side = 0;
    std::array<float, 3> mean{.5f, .5f, .5f}, stddev{.5f, .5f, .5f};
    double tokens_per_second = 0; // Qwen: zero selects unit temporal steps
};
Adapter pixtral();
Adapter glimmer();
Adapter qwen();

struct Patches {
    Model model;
    Kind kind;
    int groups, height, width; // unmerged spatial grid in patches
    int patch, temporal, merge;
    std::vector<double> timestamps; // first sampled frame of each group
    std::vector<float> pixels;
    int tokens() const { return groups * (height / merge) * (width / merge); }
};
Patches preprocess(const Media &, const Adapter &, Options = {});

// A backend owns weights from load through release, including partial failures.
// encode returns contiguous FP32 rows after the model's merger and projector.
struct Encoder {
    virtual ~Encoder() = default;
    virtual void load() = 0;
    virtual std::vector<float> encode(const Patches &) = 0;
    virtual void release() noexcept = 0;
};
struct Prompt {
    Tokens ids;
    std::vector<VisionInjection> injections;
    std::vector<Position3D> positions; // all prompt rows, including text
    int next_position = 0;             // decode continues at this logical position
    Position3D decode_position(int generated) const;
};
using Part = std::variant<Tokens, Media>;
using TimestampTokenizer = std::function<Tokens(std::string_view)>;
Prompt prepare(std::span<const Part>, const Adapter &, Encoder &, int hidden, Options = {},
               const TimestampTokenizer & = {});
} // namespace uka::mm
