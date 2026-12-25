#pragma once
#include "dsa_gvr.hpp"
#include <cstdlib>
#include <cstring>

// Exact DSA only. Neither the paper's DoSA nor DoSA++ is implemented.
// Selectors and KV decoding are independent, explicit experiments.
namespace nano::dsa {
struct Config {
  bool gvr = false, stream = false, fp8_fusion = false;
};

inline bool env_flag(const char *name) {
  const char *e = std::getenv(name);
  return e && *e && std::strcmp(e, "0") != 0;
}

inline Config execution_config() {
  const char *mode = std::getenv("UKA_NANO_DSA_MODE");
  if (mode && !std::strcmp(mode, "legacy"))
    return {};
  bool stream = env_flag("UKA_NANO_DSA_STREAM_TOPK");
  return {!stream && env_flag("UKA_NANO_DSA_GVR"), stream,
          env_flag("UKA_NANO_DSA_FP8")};
}

inline bool fusion_requested() { return execution_config().fp8_fusion; }

constexpr size_t aligned_bytes(size_t n) { return (n + 255) & ~size_t(255); }

constexpr size_t window_size(size_t rows, Config cfg) {
  if (!cfg.stream && !cfg.gvr)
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
