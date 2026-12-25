#pragma once
#include <cmath>
#include <cstdint>
#include <string>

namespace uka {

// Passed by value so graph replay and native dispatch need no global state.
// A scalar theta keeps the unscaled launch API for standalone fixtures.
struct RopeParams {
    float theta;
    float inv_factor = 1, low = 0, width = 1, amplitude = 1;
    constexpr RopeParams(float base) : theta(base) {}

#ifdef __HIPCC__
    __host__ __device__
#endif
    float frequency(int pair, int dim) const {
        const float f = powf(theta, -2.0f * float(pair) / float(dim));
        if (inv_factor == 1) return f;
        const float ramp = fminf(1.f, fmaxf(0.f, (float(pair) - low) / width));
        return f * (1.f - ramp) + f * inv_factor * ramp;
    }

#ifdef __HIPCC__
    __host__ __device__
#endif
    void sincos(int pos, int pair, int dim, float& s, float& c) const {
        sincosf(float(pos) * frequency(pair, dim), &s, &c);
        if (amplitude != 1) {
            s *= amplitude;
            c *= amplitude;
        }
    }
};

struct RopeConfig {
    uint32_t rope_dim = 64;
    float rope_freq_base = 10000000.f;
    bool yarn = false;
    uint32_t original_context = 0;
    float factor = 1, beta_fast = 32, beta_slow = 1, mscale = 1;
    float attention_factor = 0; // zero selects logarithmic amplitude

    RopeParams rope_params() const;
    std::string rope_tag() const;
};

} // namespace uka
