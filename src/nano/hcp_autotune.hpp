// Inspired by Shelf's GPU-MCU (kusuriya-labs)
#pragma once

#include "hcp.hpp"
#include <algorithm>
#include <array>
#include <optional>
#include <span>

namespace nano::hcp {

// Absence is distinct from an explicit off. An invalid winning setting
// returns nullopt so callers can diagnose it without consulting lower tiers.
inline std::optional<Mode> resolve_mode(std::optional<std::string_view> cli,
                                        std::optional<std::string_view> env) {
  bool valid;
  auto mode = parse_mode(cli.value_or(env.value_or("off")), valid);
  if (!valid)
    return std::nullopt;
  return mode;
}

enum class Workload { Unsupported, Plain, Mtp, Prefill };
// A decode step is one row; a Verify block is two rows (one draft) or four (three
// drafts). Both block widths are the MTP workload and each gets its own profile,
// because the depth policy settles on one draft for English and on none for
// Japanese, and a profile recorded for a four-row block does not describe a
// two-row one.
constexpr Workload workload(int rows) {
  if (rows == 1)
    return Workload::Plain;
  if (rows == 2 || rows == 4)
    return Workload::Mtp;
  return rows >= 8 ? Workload::Prefill : Workload::Unsupported;
}

// Latency per unit of committed work, measured in chronological ABBA order.
// One independent block is one vote. Never count the two B runs separately.
struct Abba {
  double a1, b1, b2, a2;
};

struct Profile {
  int rows;
  bool verified; // matched hardware/build/model/context and passed safety gates
  std::span<const Abba> blocks;
  Mode previous = Mode::Off; // last selection for this profile only
};

enum class Reason {
  Manual,
  Unsafe,
  Missing,
  Invalid,
  TailRegression,
  Noise,
  BelowThreshold,
  Selected
};
struct Selection {
  Mode mode;
  Reason reason;
  double median_speedup = 0;
  double p_value = 1;
};

// Exact two-sided sign test for at most ten non-tied blocks.
namespace detail {
inline double sign_p(unsigned wins, unsigned losses) {
  const unsigned n = wins + losses;
  unsigned sum = 1, term = 1;
  for (unsigned k = 1; k <= std::min(wins, losses); ++k) {
    term = term * (n - k + 1) / k;
    sum += term;
  }
  return std::min(1.0, std::ldexp(double(sum), 1 - int(n)));
}
} // namespace detail

// Called only at a safe boundary. Probe collects evidence on the host path.
// Manual dispatch still requires successful admission and a verified profile.
inline Selection select_mode(Mode request, int rows, bool admitted,
                             const Profile &profile) {
  if (request == Mode::Off || request == Mode::Probe)
    return {request, Reason::Manual};
  if (!wants_dispatch(request) || !admitted || !profile.verified ||
      rows != profile.rows || workload(rows) == Workload::Unsupported)
    return {Mode::Off, Reason::Unsafe};
  if (request == Mode::Dispatch)
    return {Mode::Dispatch, Reason::Manual};

  constexpr size_t count = 10;
  if (profile.blocks.size() > count)
    return {Mode::Off, Reason::Invalid};
  std::array<double, count> ratios{};
  std::array<double, count * 2> host{}, candidate{};
  unsigned wins = 0, losses = 0;
  for (size_t i = 0; i < profile.blocks.size(); ++i) {
    const auto [a1, b1, b2, a2] = profile.blocks[i];
    for (double time : {a1, b1, b2, a2})
      if (!std::isfinite(time) || time <= 0)
        return {Mode::Off, Reason::Invalid};
    host[2 * i] = a1;
    host[2 * i + 1] = a2;
    candidate[2 * i] = b1;
    candidate[2 * i + 1] = b2;
    const double ratio = (a1 + a2) / (b1 + b2);
    if (!std::isfinite(ratio) || ratio <= 0)
      return {Mode::Off, Reason::Invalid};
    ratios[i] = ratio;
    wins += ratio > 1;
    losses += ratio < 1;
  }
  if (profile.blocks.size() < count)
    return {Mode::Probe, Reason::Missing};

  std::sort(host.begin(), host.end());
  std::sort(candidate.begin(), candidate.end());
  std::sort(ratios.begin(), ratios.end());
  const double median = ratios[4] * 0.5 + ratios[5] * 0.5;
  const double p = detail::sign_p(wins, losses);
  const double threshold = profile.previous == Mode::Dispatch ? 1.02 : 1.05;
  // Nearest-rank p95 and p99 over 20 samples.
  if (candidate[18] > host[18] || candidate[19] > host[19])
    return {Mode::Off, Reason::TailRegression, median - 1, p};
  if (p > 0.05)
    return {Mode::Off, Reason::Noise, median - 1, p};
  if (median < threshold)
    return {Mode::Off, Reason::BelowThreshold, median - 1, p};
  return {Mode::Dispatch, Reason::Selected, median - 1, p};
}

} // namespace nano::hcp
