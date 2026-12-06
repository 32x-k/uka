#pragma once
#include "p2_sha.hpp"
#include "p2_workload.hpp"
#include "p3_sdma_workload.hpp"
#include <charconv>
#include <chrono>
#include <iostream>
#include <string_view>

namespace p3work {
using Clock = std::chrono::steady_clock;
inline constexpr unsigned warmup = 8;

inline uint32_t architecture(std::string_view arch) {
  if (arch == "gfx1201")
    return 120001;
  if (arch == "gfx1151")
    return 110501;
  throw std::invalid_argument("expected gfx1201 or gfx1151");
}

inline unsigned iterations(std::string_view argument) {
  unsigned result = 0;
  const auto end = argument.data() + argument.size();
  const auto parsed = std::from_chars(argument.data(), end, result);
  if (parsed.ec != std::errc{} || parsed.ptr != end || result == 0 ||
      result > 10000)
    throw std::invalid_argument("iterations must be between 1 and 10000");
  return result;
}

inline void initialize(std::span<uint32_t> input, uint32_t iteration) {
  for (uint32_t i = 0; i < input.size(); ++i)
    input[i] = (i + iteration) * 0x85ebca6bu ^ 0x1234abcd;
}

inline auto expected(std::span<const uint32_t> input, bool host_only) {
  std::array<uint32_t, words> result{};
  for (uint32_t i = 0; i < result.size(); ++i) {
    const auto first = transform(input[i], i);
    result[i] = host_only ? first : transform(first, i);
  }
  return result;
}

template <class Publish>
void measure(std::string_view name, unsigned count, std::span<uint32_t> input,
             std::span<uint32_t> output, bool host_only, Publish publish) {
  std::vector<double> latency;
  latency.reserve(count);
  std::string digest;
  for (unsigned i = 0; i < count + warmup; ++i) {
    initialize(input, i);
    const auto reference = expected(input, host_only);
    for (uint32_t j = 0; j < words; ++j)
      output[j] = ~reference[j];
    const auto start = Clock::now();
    publish();
    const auto end = Clock::now();
    if (!std::ranges::equal(output, reference))
      throw std::runtime_error(std::string(name) +
                               " bit mismatch at iteration " +
                               std::to_string(i));
    if (i == count + warmup - 1) {
      digest = p2work::sha256_hex(output);
      if (digest != p2work::sha256_hex(reference))
        throw std::runtime_error(std::string(name) + " SHA-256 mismatch");
    }
    if (i >= warmup)
      latency.push_back(
          std::chrono::duration<double, std::micro>(end - start).count());
  }
  const auto stats = p2work::percentiles(latency);
  std::cout << name << "_sha256=" << digest << '\n'
            << name << "_latency_us_p50=" << stats.p50 << '\n'
            << name << "_latency_us_p95=" << stats.p95 << '\n'
            << name << "_latency_us_p99=" << stats.p99 << '\n';
}
} // namespace p3work
