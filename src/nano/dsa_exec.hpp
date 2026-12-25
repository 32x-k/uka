#pragma once
#include <cstdlib>
#include <cstring>

// Common DSA execution framework.
//
// Three modes share one selection/attention skeleton:
//
//   legacy  fully lossless. The selected rows are expanded to float and the
//           scalar MQA reduction runs over that buffer. This is the default
//           whenever the cost model cannot prove a win.
//   dosa    exact. The same selected set, but the MQA kernel reads the packed
//           FP8 rows directly (no gather buffer) and may use the sampled /
//           streaming selectors when their cost model says they win. Exact
//           top-k is preserved by the full-range fallback in both selectors.
//   dosa++  approximate. Only reachable by an explicit request
//           (`UKA_NANO_DSA_MODE=dosa++`); it may keep a candidate window when
//           it overflows instead of falling back to the full radix. It is
//           gated by the Two-tier rules and is never auto-selected.
//
// The cost model is a measurement fit, not a guess: the numbers in the
// comments are the `uka-nano-bench --dsa-gvr` medians on this machine.
namespace nano::dsa {

enum class Mode { legacy, dosa, dosa_pp };

struct Config {
  Mode mode = Mode::legacy;
  bool explicit_mode = false;
  bool gvr = false;
  bool stream = false;
  bool fp8_fusion = false;
  bool approximate = false;
  int cap = 8192;
  int sample = 4096;
};

inline bool env_flag(const char *name, bool fallback = false) {
  const char *e = std::getenv(name);
  if (!e || !e[0])
    return fallback;
  return std::strcmp(e, "0") != 0;
}

// Allocation happens before the device is queried, so the budget path must
// predict whether a candidate window will be requested. Only the explicit
// opt-ins (and the explicit dosa++ mode) ever ask for one.
inline bool window_requested() {
  const char *m = std::getenv("UKA_NANO_DSA_MODE");
  if (m && !std::strcmp(m, "legacy"))
    return false;
  return env_flag("UKA_NANO_DSA_GVR") ||
         env_flag("UKA_NANO_DSA_STREAM_TOPK") ||
         (m && (!std::strcmp(m, "dosa++") || !std::strcmp(m, "dosa-plus")));
}

// Static prediction used by the allocation path: the fused attention buffer
// (the 4 MiB gather target) is only needed when the resolved mode keeps the
// legacy gather.
inline bool fusion_requested() {
  const char *m = std::getenv("UKA_NANO_DSA_MODE");
  if (m && !std::strcmp(m, "legacy"))
    return false;
  return env_flag("UKA_NANO_DSA_FP8", false);
}

inline const char *mode_name(Mode m) {
  switch (m) {
  case Mode::dosa:
    return "dosa";
  case Mode::dosa_pp:
    return "dosa++";
  default:
    return "legacy";
  }
}

inline Mode parse_mode(const char *v) {
  if (!v || !v[0])
    return Mode::legacy;
  if (!std::strcmp(v, "dosa++") || !std::strcmp(v, "dosa-plus"))
    return Mode::dosa_pp;
  if (!std::strcmp(v, "dosa"))
    return Mode::dosa;
  return Mode::legacy;
}

// 0 = R9700 (gfx1201, ~1.5 TB/s HBM), 1 = 8060S (gfx1151, UMA, ~0.25 TB/s).
inline int arch_from_name(const char *name) {
  return name && std::strstr(name, "1201") ? 0 : 1;
}

// Exact radix over `limit` keys. Fit to the measured choose() medians:
// 135 us @ 4096, 262 us @ 32768, 797 us @ 131072 on the R9700.
inline double radix_us(int limit, int arch) {
  const double launch = arch == 0 ? 100.0 : 180.0;
  const double per_key = arch == 0 ? 0.0055 : 0.011;
  return launch + per_key * double(limit);
}

// Legacy expands 2048 rows x 512 channels to float and reads them back.
inline double gather_us(int arch) {
  const double bytes = 2.0 * 2048.0 * 512.0 * 4.0;
  return bytes / (arch == 0 ? 1.5e12 : 0.25e12) * 1e6;
}

// The sampled window adds a 4096-key sample scan, an estimate pass and a
// candidate scan that still touches every key with atomics. Measured: 412 us
// vs 136 us @ 4096, 589 vs 263 @ 32768, 1240 vs 798 @ 131072 (R9700), i.e.
// 1.5-3x the exact radix, so the model never prefers it today. If a future
// candidate filter gets cheaper, this fit is the single place to change.
inline bool window_wins(int limit, int arch) {
  const double full = radix_us(limit, arch);
  const double window = 1.3 * full + (arch == 0 ? 120.0 : 240.0);
  return window < full;
}

inline double cost_us(Mode mode, int limit, int arch, bool fusion) {
  const double select = radix_us(limit, arch);
  const double gather = fusion ? 0.0 : gather_us(arch);
  switch (mode) {
  case Mode::legacy:
    return select + gather_us(arch);
  case Mode::dosa:
    return select + gather;
  case Mode::dosa_pp:
    return 0.8 * select;
  }
  return select + gather_us(arch);
}

// Resolve the mode. An explicit `UKA_NANO_DSA_MODE` wins over the cost model.
// The per-selector environment flags are explicit opt-ins and are always
// honoured (that is how the A/B measurements are taken); the auto path never
// turns them on, because window_wins() is false on both GPUs.
inline Config select(int limit, int arch) {
  Config c;
  const char *m = std::getenv("UKA_NANO_DSA_MODE");
  c.explicit_mode = m && m[0];
  const bool fusion = env_flag("UKA_NANO_DSA_FP8", false);
  c.mode = c.explicit_mode
               ? parse_mode(m)
               : (cost_us(Mode::dosa, limit, arch, fusion) <
                          cost_us(Mode::legacy, limit, arch, fusion)
                      ? Mode::dosa
                      : Mode::legacy);
  c.gvr = env_flag("UKA_NANO_DSA_GVR");
  c.stream = env_flag("UKA_NANO_DSA_STREAM_TOPK");
  if (c.mode == Mode::dosa_pp) {
    c.approximate = true;
    c.stream = true;
    c.fp8_fusion = env_flag("UKA_NANO_DSA_FP8", false);
  } else if (c.mode == Mode::legacy) {
    c.gvr = c.stream = false;
    c.fp8_fusion = false;
  } else {
    c.fp8_fusion = env_flag("UKA_NANO_DSA_FP8", false);
  }
  if (c.gvr && c.stream)
    c.gvr = false; // stream is the stronger window; keep one active
  return c;
}

} // namespace nano::dsa
