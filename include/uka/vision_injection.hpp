#pragma once
#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace uka {
struct Position3D {
    int32_t t, h, w;
    bool operator==(const Position3D &) const = default;
};

// Host-side interface shared by all weight formats. Offsets count physical
// prompt rows, independently of logical M-RoPE coordinates.
struct VisionInjection {
    int start_pos = 0;
    int n_tokens = 0;
    std::vector<float> embeds;
    std::vector<Position3D> positions;
};

inline bool valid_injections(std::span<const VisionInjection> inputs, int rows, int width) {
    int end = 0;
    for (const auto &in : inputs) {
        if (width <= 0 || in.start_pos < end || in.n_tokens <= 0 || in.start_pos > rows - in.n_tokens ||
            in.embeds.size() != size_t(in.n_tokens) * width ||
            (!in.positions.empty() && in.positions.size() != size_t(in.n_tokens)))
            return false;
        end = in.start_pos + in.n_tokens;
    }
    return true;
}

// Visit the intersection with a prefill chunk, after valid_injections().
template <class Write>
bool visit_injections(std::span<const VisionInjection> inputs, int offset, int rows, int width, Write write) {
    for (const auto &in : inputs) {
        const int first = std::max(offset, in.start_pos);
        const int last = std::min(offset + rows, in.start_pos + in.n_tokens);
        if (first >= last)
            continue;
        const size_t source = first - in.start_pos;
        auto pos = std::span(in.positions);
        if (!pos.empty())
            pos = pos.subspan(source, last - first);
        if (!write(first - offset, std::span(in.embeds).subspan(source * width, size_t(last - first) * width),
                   pos))
            return false;
    }
    return true;
}
} // namespace uka
