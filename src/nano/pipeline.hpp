#pragma once
#include "reference.hpp"

namespace nano {
// Inputs are the outputs of the learned projections, before convolution,
// softplus, sigmoid and gate activation. State includes the convolution cache.
inline Vec decode(GDP &g, Input projected, Input taps, Input beta, Input alpha,
                  Input log_a, Input dt_bias, Input gate, Input gain) {
  require(beta.size() == R * H && alpha.size() == H && gate.size() == H * V &&
          gain.size() == H * V && log_a.size() == H && dt_bias.size() == H);
  auto mixed = g.conv.step(projected, taps);
  Token t{};
  std::copy_n(mixed.begin(), H * K, t.q);
  std::copy_n(mixed.begin() + H * K, R * H * K, t.k);
  std::copy_n(mixed.begin() + (1 + R) * H * K, R * H * V, t.v);
  std::copy(beta.begin(), beta.end(), t.beta);
  std::copy(alpha.begin(), alpha.end(), t.decay);
  std::copy(gate.begin(), gate.end(), t.gate);
  std::copy(gain.begin(), gain.end(), t.gain);
  t.prepare(log_a, dt_bias);
  return g.step(t);
}

struct Pair {
  MX up, down;
};
struct ShortcutMoE {
  MX project, router, restore;
  Pair shared;
  Input gain, bias;
  // Fetch only selected pairs, indexed by global expert ID.
  template <class Fetch>
  Vec step(Input shortcut, Input current, Fetch fetch,
           Layout layout = Layout::Shortcut) const {
    require(current.size() == D && shortcut.size() == D);
    auto hidden = shared.up.gemv(current);
    require(hidden.size() == F);
    for (float &v : hidden)
      v = activation(v);
    return moe(
        shortcut, shared.down.gemv(hidden), gain, bias,
        [&](Input x) { return project.gemv(x); },
        [&](Input x) { return router.gemv(x); },
        [&](int id, Input x) {
          auto w = fetch(id);
          return expert(x, w.up, w.down);
        },
        [&](Input x) { return restore.gemv(x); }, layout);
  }
};
} // namespace nano
