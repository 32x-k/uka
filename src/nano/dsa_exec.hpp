#pragma once
#include "dsa.hpp"
#include "dsa_gvr.hpp"
#include <cstdlib>
#include <cstring>

// Selectors and KV decoding are independent.
namespace nano::dsa {
enum class Selector { Standard, Dosa, Plus };
inline constexpr int gvr_start = 49152;
struct Config {
  bool gvr = false, stream = false, fp8_fusion = false;
  int min_keys = 0;
  Selector selector = Selector::Standard;

  int radix = 0;

  constexpr bool reuse_attention() const { return gvr && min_keys > 0; }

  // Use the shortest row so a causal batch never promotes a short prefix.
  constexpr bool use_gvr(int keys) const { return gvr && keys >= min_keys; }
  constexpr Selector for_pass(bool prefill) const {
    return !prefill && selector == Selector::Plus ? Selector::Standard : selector;
  }
};

inline bool env_flag(const char *name) {
  const char *e = std::getenv(name);
  return e && *e && std::strcmp(e, "0") != 0;
}

inline Config base_config(int limit) {
  const char *mode = std::getenv("UKA_NANO_DSA_MODE");
  if (mode && !std::strcmp(mode, "legacy"))
    return {};
  if (mode && (!std::strcmp(mode, "dosa") || !std::strcmp(mode, "dosa++")))
    return {false, false, env_flag("UKA_NANO_DSA_FP8"), 0,
            !std::strcmp(mode, "dosa") ? Selector::Dosa : Selector::Plus};
  bool stream = env_flag("UKA_NANO_DSA_STREAM_TOPK");
  const char *override_gvr = std::getenv("UKA_NANO_DSA_GVR");
  if (!stream && !override_gvr && limit >= gvr_start &&
      mode && !std::strcmp(mode, "auto"))
    return {true, false, env_flag("UKA_NANO_DSA_FP8"), gvr_start};
  bool gvr = !stream && env_flag("UKA_NANO_DSA_GVR");
  bool tiled = (!mode || !*mode) && !stream && !gvr && limit > top;
  return {gvr, stream, env_flag("UKA_NANO_DSA_FP8"), 0,
          tiled ? Selector::Plus : Selector::Standard};
}

inline Config execution_config(int limit = 0) {
  Config cfg = base_config(limit);
  const char *bits = std::getenv("UKA_NANO_DSA_RADIX");
  const char *mode = std::getenv("UKA_NANO_DSA_MODE");
  if (bits && !cfg.stream && (!mode || std::strcmp(mode, "legacy")) &&
      (!std::strcmp(bits, "10") || !std::strcmp(bits, "11"))) {
    cfg.radix = bits[1] == '1' ? 11 : 10;
    cfg.gvr = true;
    cfg.min_keys = top + 1;
  }
  return cfg;
}

inline bool fusion_requested() { return execution_config().fp8_fusion; }

constexpr size_t aligned_bytes(size_t n) { return (n + 255) & ~size_t(255); }

constexpr size_t window_size(size_t rows, Config cfg) {
  if (cfg.reuse_attention() || (!cfg.stream && !cfg.gvr))
    return 0;
  return aligned_bytes(rows * gvr::cap_default * sizeof(unsigned)) +
         aligned_bytes(rows * gvr::cap_default * sizeof(int)) +
         2 * aligned_bytes(rows * sizeof(unsigned)) +
         aligned_bytes(rows * gvr::sample_default * sizeof(float));
}

constexpr size_t gather_bytes(size_t rows, size_t k, Config cfg) {
  return cfg.fp8_fusion ? 0 : rows * k * 512 * sizeof(float);
}

constexpr size_t attention_bytes(size_t rows, size_t k, Config cfg) {
  return cfg.fp8_fusion ? rows * k * 16 * sizeof(float)
                        : gather_bytes(rows, k, cfg);
}

// Transfer floor only (GDDR6 and LPDDR5X respectively). Never use this
// estimate to promote a kernel without measured end-to-end results.
constexpr double gather_us(int arch) {
  return 2.0 * gather_bytes(1, 2048, {}) / (arch == 0 ? 640e9 : 256e9) * 1e6;
}

constexpr int batch_samples(int pos, int rows) {
  return std::min(pos + rows, gvr::sample_default);
}
constexpr bool needs_selection(int pos, int rows, int k) {
  return pos + rows > k;
}
} // namespace nano::dsa
