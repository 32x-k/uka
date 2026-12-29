#include "uka/vision_cpu.hpp"
#include <bit>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace uka::mm {
namespace {
using Matrix = std::vector<float>;
void check(bool ok) {
    if (!ok)
        throw std::invalid_argument("incompatible vision tower dimensions");
}

float coefficient(float x) { return x; }
float coefficient(uint16_t x) { return std::bit_cast<float>(uint32_t(x) << 16); }

template <typename T>
Matrix linear_impl(const Linear &layer, std::span<const float> x, size_t rows, const std::vector<T> &weights) {
    check(rows && !x.empty() && x.size() % rows == 0 && layer.out > 0);
    const size_t n = x.size() / rows, m = layer.out;
    check(weights.size() / m == n && weights.size() % m == 0 &&
          (layer.bias.empty() || layer.bias.size() == m) && rows <= Matrix().max_size() / m);
    Matrix out(rows * m);
    // Large image towers stream gigabytes of weights. Process 16 patches
    // together, vectorizing across independent rows without reassociating
    // any dot product. Each worker owns a disjoint band of output channels.
    if (rows >= 4 && m >= 1024 && n >= 512) {
        constexpr size_t tile = 16;
        const size_t blocks = (rows + tile - 1) / tile;
        check(blocks <= Matrix().max_size() / tile / n);
        Matrix packed(blocks * n * tile);
        for (size_t r = 0; r < rows; ++r)
            for (size_t k = 0; k < n; ++k)
                packed[(r / tile * n + k) * tile + r % tile] = x[r * n + k];
        const auto workers = std::clamp(std::thread::hardware_concurrency(), 1u, 16u);
        {
            std::vector<std::jthread> threads;
            for (unsigned t = 0; t < workers; ++t)
                threads.emplace_back([&, t] {
                    for (size_t d = t * m / workers; d < (t + 1) * m / workers; ++d)
                        for (size_t b = 0; b < blocks; ++b) {
                            std::array<float, tile> sums;
                            sums.fill(layer.bias.empty() ? 0 : layer.bias[d]);
                            for (size_t k = 0; k < n; ++k) {
                                float weight = coefficient(weights[d * n + k]);
                                for (size_t j = 0; j < tile; ++j)
                                    sums[j] += packed[(b * n + k) * tile + j] * weight;
                            }
                            for (size_t j = 0; j < std::min(tile, rows - b * tile); ++j)
                                out[(b * tile + j) * m + d] = sums[j];
                        }
                });
        }
        return out;
    }
    for (size_t r = 0; r < rows; ++r)
        for (size_t d = 0; d < m; ++d) {
            float sum = layer.bias.empty() ? 0 : layer.bias[d];
            for (size_t k = 0; k < n; ++k)
                sum += x[r * n + k] * coefficient(weights[d * n + k]);
            out[r * m + d] = sum;
        }
    return out;
}

Matrix linear(const Linear &layer, std::span<const float> x, size_t rows) {
    if (layer.bf16.empty())
        return linear_impl(layer, x, rows, layer.weight);
    check(layer.weight.empty());
    return linear_impl(layer, x, rows, layer.bf16);
}

Matrix norm(const Matrix &x, size_t rows, const Norm &w, bool rms, float eps) {
    const size_t d = x.size() / rows;
    check((w.scale.empty() || w.scale.size() == d) && (w.bias.empty() || w.bias.size() == d));
    Matrix y(x.size());
    for (size_t r = 0; r < rows; ++r) {
        auto row = std::span(x).subspan(r * d, d);
        float mean = rms ? 0 : std::accumulate(row.begin(), row.end(), 0.f) / d;
        float sum = 0;
        for (float v : row)
            sum += (v - mean) * (v - mean);
        float inv = 1 / std::sqrt(sum / d + eps);
        for (size_t i = 0; i < d; ++i)
            y[r * d + i] =
                (row[i] - mean) * inv * (w.scale.empty() ? 1 : w.scale[i]) + (w.bias.empty() ? 0 : w.bias[i]);
    }
    return y;
}

void gelu(Matrix &x, bool approximate) {
    for (float &v : x)
        v *= .5f * (1 + (approximate ? std::tanh(.79788456f * v * (1 + .044715f * v * v))
                                     : std::erf(v * .70710678f)));
}

void add(Matrix &x, const Matrix &residual) {
    check(x.size() == residual.size());
    for (size_t i = 0; i < x.size(); ++i)
        x[i] += residual[i];
}

Matrix attention(const Matrix &x, const Block &b, const Tower &t, int h, int w) {
    const size_t rows = size_t(h) * w, d = x.size() / rows, head = d / t.heads;
    auto q = linear(b.q, x, rows), k = linear(b.k, x, rows), v = linear(b.v, x, rows);
    check(q.size() == x.size() && k.size() == x.size() && v.size() == x.size() && b.window >= 0);
    const bool pix = t.model == Model::Pixtral;
    for (size_t r = 0; r < rows; ++r)
        for (size_t base = r * d; base < (r + 1) * d; base += head) {
            for (size_t j = 0; j < head / 2; ++j) {
                bool second = j >= head / 4;
                size_t coord = second == pix ? r % w : r / w;
                size_t freq = 2 * (j % (head / 4)) + (pix && second);
                float angle = (coord + !pix) * std::pow(t.theta, -2.f * freq / head);
                float cs = std::cos(angle), sn = std::sin(angle);
                for (auto m : {&q, &k}) {
                    auto &a = (*m)[base + j];
                    auto &z = (*m)[base + j + head / 2];
                    float tmp = a * cs - z * sn;
                    z = z * cs + a * sn;
                    a = tmp;
                }
            }
        }
    // Online softmax with no quadratic score allocation.
    Matrix y(x.size());
    const size_t side = b.window ? b.window : std::max(h, w);
    for (size_t r = 0; r < rows; ++r)
        for (size_t c = 0; c < d; c += head) {
            size_t y0 = r / w / side * side, x0 = r % w / side * side;
            float peak = -INFINITY, total = 0;
            auto dst = y.data() + r * d + c;
            for (size_t iy = y0; iy < std::min(size_t(h), y0 + side); ++iy)
                for (size_t ix = x0; ix < std::min(size_t(w), x0 + side); ++ix) {
                    size_t src = (iy * w + ix) * d + c;
                    float score = 0;
                    for (size_t i = 0; i < head; ++i)
                        score += q[r * d + c + i] * k[src + i];
                    score /= std::sqrt(float(head));
                    float next = std::max(peak, score), a = std::exp(peak - next), p = std::exp(score - next);
                    for (size_t i = 0; i < head; ++i)
                        dst[i] = dst[i] * a + p * v[src + i];
                    total = total * a + p;
                    peak = next;
                }
            for (size_t i = 0; i < head; ++i)
                dst[i] /= total;
        }
    return linear(b.output, y, rows);
}

void glimmer_positions(Matrix &x, const Tower &t, int h, int w) {
    const int side = t.position_side, d = t.patch.out;
    check(side > 0 && t.positions.size() / d == size_t(side) * side && t.positions.size() % d == 0);
    // The learned grid is transposed; sample at pixel centers with zero padding.
    for (int r = 0; r < h; ++r)
        for (int c = 0; c < w; ++c) {
            double u = (r + .5) * side / h - .5, v = (c + .5) * side / w - .5;
            int x0 = int(std::floor(u)), y0 = int(std::floor(v));
            for (int j = 0; j < 2; ++j)
                for (int i = 0; i < 2; ++i) {
                    int a = x0 + i, b = y0 + j;
                    if (a < 0 || b < 0 || a >= side || b >= side)
                        continue;
                    float weight = (1 - std::abs(u - a)) * (1 - std::abs(v - b));
                    for (int k = 0; k < d; ++k)
                        x[(size_t(r) * w + c) * d + k] +=
                            weight * t.positions[(size_t(b) * side + a) * d + k];
                }
        }
}

Matrix group(const Tower &t, const Patches &p, std::span<const float> pixels) {
    const int h = p.height, w = p.width, m = p.merge;
    const size_t n = size_t(h) * w, d = t.patch.out, rows = n / m / m;
    bool pix = t.model == Model::Pixtral;
    auto x = linear(t.patch, pixels, n);
    if (!pix)
        glimmer_positions(x, t, h, w);
    x = norm(x, n, t.pre, pix, t.epsilon);
    for (const auto &b : t.layers) {
        add(x, attention(norm(x, n, b.attention, pix, t.epsilon), b, t, h, w));
        auto input = norm(x, n, b.ffn, pix, t.epsilon);
        auto y = linear(b.up, input, n);
        if (pix) {
            auto gate = linear(b.gate, input, n);
            check(gate.size() == y.size());
            gelu(gate, false);
            for (size_t i = 0; i < y.size(); ++i)
                y[i] *= gate[i];
        } else
            gelu(y, false);
        add(x, linear(b.down, y, n));
    }
    x = norm(x, n, t.post, pix, t.epsilon);
    Matrix merged;
    merged.reserve(x.size());
    for (int r = 0; r < h; r += m)
        for (int c = 0; c < w; c += m)
            for (size_t channel = 0; channel < d; ++channel)
                for (int y = 0; y < m; ++y)
                    for (int z = 0; z < m; ++z)
                        merged.push_back(x[(size_t(r + y) * w + c + z) * d + channel]);
    if (pix)
        merged = linear(t.merger, merged, rows);
    auto y = linear(t.fc1, merged, rows);
    gelu(y, pix);
    y = linear(t.fc2, y, rows);
    if (pix)
        return y;
    gelu(y, false);
    return norm(linear(t.projection, y, rows), rows, {}, true, t.epsilon);
}
} // namespace

std::span<const Position3D> inject_cpu(const Prompt &prompt, int offset, int width,
                                       std::span<float> embeddings) {
    check(width > 0 && offset >= 0 && embeddings.size() % width == 0 &&
          prompt.ids.size() == prompt.positions.size() &&
          prompt.ids.size() <= std::numeric_limits<int>::max() && size_t(offset) <= prompt.ids.size() &&
          embeddings.size() / width <= prompt.ids.size() - offset &&
          valid_injections(prompt.injections, int(prompt.ids.size()), width));
    int count = int(embeddings.size() / width);
    visit_injections(prompt.injections, offset, count, width, [&](int dst, auto data, auto) {
        std::ranges::copy(data, embeddings.begin() + size_t(dst) * width);
        return true;
    });
    return std::span(prompt.positions).subspan(offset, count);
}

void rotate_cpu(std::span<float> head, Position3D position, std::span<const float> frequencies,
                std::span<const uint8_t> axes) {
    check(axes.size() == frequencies.size() && axes.size() <= head.size() / 2 &&
          std::ranges::all_of(axes, [](uint8_t axis) { return axis < 3; }));
    int coords[] = {position.t, position.h, position.w};
    for (size_t i = 0; i < axes.size(); ++i) {
        float angle = frequencies[i] * coords[axes[i]], c = std::cos(angle), s = std::sin(angle);
        float a = head[i], b = head[i + axes.size()];
        head[i] = a * c - b * s;
        head[i + axes.size()] = a * s + b * c;
    }
}

void CpuEncoder::load() {
    weights_ = loader_();
    check(weights_ && weights_->heads > 0 && weights_->patch.out > 0 &&
          weights_->patch.out % weights_->heads == 0 && (weights_->patch.out / weights_->heads) % 4 == 0 &&
          weights_->epsilon > 0 && weights_->theta > 0 && weights_->model != Model::Qwen);
}
Matrix CpuEncoder::encode(const Patches &p) {
    check(weights_ && weights_->model == p.model && p.groups > 0 && p.height > 0 && p.width > 0 &&
          p.merge > 0 && p.height % p.merge == 0 && p.width % p.merge == 0 &&
          p.pixels.size() % p.groups == 0);
    Matrix all;
    size_t stride = p.pixels.size() / p.groups;
    for (int g = 0; g < p.groups; ++g) {
        auto features = group(*weights_, p, std::span(p.pixels).subspan(g * stride, stride));
        all.insert(all.end(), features.begin(), features.end());
    }
    return all;
}
} // namespace uka::mm
