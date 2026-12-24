#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace nano {
using byte = uint8_t;
using Vec = std::vector<float>;
using Input = std::span<const float>;
constexpr int H = 24, K = 128, V = 64, R = 3, D = 3072, L = 768, E = 512,
              A = 10, F = 4096;
inline void require(bool ok) {
  if (!ok)
    throw std::invalid_argument("invalid Nano tensor");
}
inline float scale(byte s) {
  return s == 255 ? NAN : std::ldexp(1.f, int(s) - 127);
}
inline float fp4(byte x) {
  constexpr float table[] = {0, .5, 1, 1.5, 2, 3, 4, 6};
  return (x & 8) ? -table[x & 7] : table[x & 7];
}
inline float fp8(byte x) {
  int m = x & 127, e = m >> 3;
  if (m == 127)
    return NAN;
  float v = std::ldexp(float((m & 7) + (e ? 8 : 0)), std::max(1, e) - 10);
  return x & 128 ? -v : v;
}
struct MX {
  int cols;
  bool four;
  std::span<const byte> data, scales;
  float operator[](size_t i) const {
    return scale(scales[i / 32]) *
           (four ? fp4(data[i / 2] >> (4 * (i % 2))) : fp8(data[i]));
  }
  Vec gemv(Input x) const {
    require(cols > 0 && cols % 32 == 0 && x.size() == size_t(cols) &&
            data.size() == scales.size() * (four ? 16 : 32) &&
            scales.size() * 32 % cols == 0);
    Vec y(scales.size() * 32 / cols);
    for (size_t i = 0; i < y.size(); ++i)
      for (int j = 0; j < cols; ++j)
        y[i] += (*this)[i * cols + j] * x[j];
    return y;
  }
};
struct Block4 {
  std::array<byte, 16> data{};
  byte exponent;
};
inline Block4 pack(Input x) {
  require(x.size() == 32);
  float peak = 0;
  for (float v : x) {
    require(std::isfinite(v));
    peak = std::max(peak, std::abs(v));
  }
  Block4 b{};
  b.exponent = peak ? std::clamp(std::ilogb(peak) - 2 + 127, 0, 254) : 0;
  for (int i = 0; i < 32; i++) {
    float v = std::abs(x[i]) / scale(b.exponent);
    int best = 0;
    for (int j = 1; j <= 7; j++) {
      float mid = (fp4(j) + fp4(j - 1)) * .5f;
      if (v > mid || (v == mid && j % 2 == 0))
        best = j;
    }
    b.data[i / 2] |= (best + (std::signbit(x[i]) ? 8 : 0)) << (4 * (i % 2));
  }
  return b;
}
inline float activation(float x) {
  float a = 16 * std::tanh(std::max(x, 0.f) / 16);
  return a * a;
}
// The router weight. The exponential is taken in double and the result is
// rounded once, and every side that claims to agree with this reference - the
// host path in exl3_int8.hpp and the device router in hcp.hpp - evaluates this
// same expression. `std::exp(-x)` on a float calls the float overload, and the
// device's float exp and glibc's expf disagree in the last bit for a small
// minority of inputs (274 in a million at x=-2.82); a router weight one bit
// apart publishes a different top-A order when two keys tie. Both libms round a
// double exponential to well inside half an ulp of the float, so the two sides
// compute the same float; device_test.cpp proves it on both cards.
inline float sigmoid(float x) { return float(1 / (1 + std::exp(double(-x)))); }
inline void rms(std::span<float> x, Input gain) {
  require(x.size() == gain.size() && !x.empty());
  float inv =
      1 / std::sqrt(std::inner_product(x.begin(), x.end(), x.begin(), 0.0) /
                        x.size() +
                    1e-5f);
  for (size_t i = 0; i < x.size(); ++i)
    x[i] = x[i] * inv * gain[i];
}
using Triple = std::array<float, 3>;
struct Wide {
  std::array<Vec, 3> streams;
  explicit Wide(const Vec &x) : streams{x, x, x} {}
  Vec read(Triple logits, Input gain) const {
    Vec x(streams[0].size());
    for (int s = 0; s < 3; s++)
      for (size_t i = 0; i < x.size(); i++)
        x[i] += sigmoid(logits[s]) * streams[s][i];
    rms(x, gain);
    return x;
  }
  void write(Input x, Triple logits, Triple retention) {
    require(x.size() == streams[0].size());
    for (int s = 0; s < 3; s++) {
      float keep = 1 - .1f * sigmoid(-retention[s]), w = 2 * sigmoid(logits[s]);
      for (size_t i = 0; i < x.size(); i++)
        streams[s][i] = keep * streams[s][i] + w * x[i];
    }
  }
};

// Projected inputs in [step,head,feature] order. beta, decay and gate
// are prepared once per token before the state update.
struct Token {
  float q[H * K], k[R * H * K], v[R * H * V], beta[R * H], decay[H],
      gate[H * V], gain[H * V];
  void prepare(Input log_a, Input dt_bias) {
    require(log_a.size() == H && dt_bias.size() == H);
    auto normalize = [](float *p) {
      float z = std::sqrt(std::inner_product(p, p + K, p, 0.f) + 1e-6f);
      for (int i = 0; i < K; i++)
        p[i] /= z;
    };
    for (int h = 0; h < H; h++) {
      normalize(q + h * K);
      float x = decay[h] + dt_bias[h];
      decay[h] =
          std::exp(-std::exp(log_a[h]) *
                   (std::max(x, 0.f) + std::log1p(std::exp(-std::abs(x)))));
    }
    for (int i = 0; i < R * H; i++) {
      normalize(k + i * K);
      beta[i] = sigmoid(beta[i]);
    }
    for (float &g : gate)
      g *= sigmoid(g);
  }
};
struct Conv4 {
  static constexpr int width = H * (K + R * (K + V));
  Vec history = Vec(3 * width);
  Vec step(Input x, Input weights) {
    require(x.size() == width && weights.size() == 4 * width);
    Vec y(width);
    for (int i = 0; i < width; i++) {
      float a = x[i] * weights[4 * i + 3];
      for (int j = 0; j < 3; j++)
        a += history[j * width + i] * weights[4 * i + j];
      y[i] = a * sigmoid(a);
    }
    std::copy(history.begin() + width, history.end(), history.begin());
    std::copy(x.begin(), x.end(), history.begin() + 2 * width);
    return y;
  }
};
struct GDP {
  Vec state = Vec(H * V * K);
  Conv4 conv;
  template <int lanes = 1> Vec step(const Token &t) {
    static_assert(lanes == 1 || lanes == 16);
    auto dot = [](const float *x, const float *y) {
      float partial[lanes] = {};
      for (int i = 0; i < K; i++)
        partial[i % lanes] += x[i] * y[i];
      for (int d = lanes / 2; d; d /= 2)
        for (int i = 0; i < d; i++)
          partial[i] += partial[i + d];
      return partial[0];
    };
    Vec y(H * V);
    for (int h = 0; h < H; h++) {
      for (int j = h * V; j < (h + 1) * V; j++) {
        float *s = state.data() + j * K;
        for (int i = 0; i < K; i++)
          s[i] *= t.decay[h];
        for (int r = 0; r < R; r++) {
          int b = r * H + h;
          auto k = t.k + b * K;
          float delta = (t.v[r * H * V + j] - dot(s, k)) * t.beta[b];
          for (int i = 0; i < K; i++)
            s[i] += delta * k[i];
        }
        y[j] = dot(s, t.q + h * K) * (1 / std::sqrt(float(K))) * t.gate[j];
      }
      rms(std::span(y).subspan(h * V, V), Input(t.gain + h * V, V));
    }
    return y;
  }
};
struct Verify {
  GDP committed, trial;
  void rollback() { trial = committed; }
  void commit() { committed = trial; }
};
struct Choice {
  int id;
  float weight;
};
inline auto route(Input logits, Input bias) {
  require(logits.size() == E && bias.size() == E);
  // Descending by (weight + bias) with ties kept in ascending ID order, which
  // is exactly what a stable sort of the full E entries yields. A bounded
  // insertion keeps this off the allocation and comparison path per token.
  std::array<Choice, A> top;
  std::array<float, A> keys;
  // The finiteness check keeps its own pass: with the throw out of the body the
  // sigmoid loop vectorises, and a prefill chunk runs this once per row per
  // layer.
  for (int i = 0; i < E; i++)
    require(std::isfinite(logits[i]) && std::isfinite(bias[i]));
  int kept = 0;
  for (int i = 0; i < E; i++) {
    Choice c{i, sigmoid(logits[i])};
    float key = c.weight + bias[i];
    // A full window keeps its keys descending, so a key that does not beat the
    // last one cannot enter and the insertion scan is skipped.
    if (kept == A && !(key > keys[A - 1]))
      continue;
    int p = 0;
    while (p < kept && !(key > keys[p]))
      p++;
    if (p == kept) {
      if (kept < A) {
        top[kept] = c;
        keys[kept++] = key;
      }
      continue;
    }
    if (kept < A)
      kept++;
    for (int k = kept - 1; k > p; k--) {
      top[k] = top[k - 1];
      keys[k] = keys[k - 1];
    }
    top[p] = c;
    keys[p] = key;
  }
  float sum = 0;
  for (auto a : top)
    sum += a.weight;
  require(sum > 0);
  for (auto &a : top)
    a.weight *= 3.16f / sum;
  return top;
}
inline Vec expert(Input x, MX up, MX down) {
  require(x.size() == L && up.four && down.four);
  auto a = up.gemv(x);
  require(a.size() == F);
  for (auto &v : a)
    v = activation(v);
  auto y = down.gemv(a);
  require(y.size() == L);
  return y;
}
enum class Layout { Shortcut, LatentFirst };
// Use caller-supplied projections so only selected expert weights need storage.
// shortcut is read before attention. shared is evaluated after attention.
template <class Project, class Router, class Expert, class Restore>
Vec moe(Input shortcut, Input shared, Input gain, Input bias, Project project,
        Router router, Expert run, Restore restore,
        Layout layout = Layout::Shortcut) {
  require(shortcut.size() == D && shared.size() == D);
  Vec z = project(shortcut), out(L);
  require(z.size() == L);
  bool first = layout == Layout::LatentFirst;
  if (first)
    rms(z, gain);
  for (auto a : route(router(first ? Input(z) : shortcut), bias)) {
    auto v = run(a.id, z);
    require(v.size() == L);
    for (int i = 0; i < L; i++)
      out[i] += v[i] * a.weight;
  }
  if (!first)
    rms(out, gain);
  auto y = restore(out);
  require(y.size() == D);
  for (int i = 0; i < D; i++)
    y[i] += shared[i];
  return y;
}
} // namespace nano
