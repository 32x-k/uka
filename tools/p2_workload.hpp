#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace p2work {

inline constexpr uint32_t block_threads = 64;
inline constexpr size_t chain_steps = 4;
inline constexpr size_t lanes = 4;
inline constexpr uint32_t lane_elements = 256;
inline constexpr size_t total_elements = lanes * lane_elements;
inline constexpr uint32_t max_width = lane_elements;

struct VerifyCase {
  uint32_t lane, width;
};

inline constexpr std::array cases{
    VerifyCase{0, 24},  VerifyCase{1, 64},  VerifyCase{2, 40},
    VerifyCase{3, 128}, VerifyCase{0, 72},  VerifyCase{1, 192},
    VerifyCase{2, 136}, VerifyCase{3, 256},
};

inline constexpr uint32_t round_value(size_t step) {
  return 0x51c0u + uint32_t(step) * 0x101u;
}
inline constexpr uint32_t groups_for_width(uint32_t width) {
  return (width + block_threads - 1) / block_threads;
}
inline constexpr size_t lane_offset(uint32_t lane) {
  return size_t(lane) * lane_elements;
}

inline constexpr uint32_t mix32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}
inline constexpr uint32_t input_at(uint32_t lane, uint32_t index) {
  return mix32(0x2a11c0deu ^ lane * 0x9e3779b9u ^ index * 0x85ebca6bu);
}
inline constexpr uint32_t initial_output_at(uint32_t lane, uint32_t index) {
  return mix32(0x6e57ac11u ^ lane * 0xc2b2ae35u ^ index * 0x27d4eb2du);
}
inline constexpr uint32_t step_operand(uint32_t round, uint32_t index) {
  return round * 0x9e3779b9u + (index ^ (round << 5));
}
inline void step_cpu(std::span<const uint32_t> input,
                     std::span<uint32_t> output, uint32_t lane,
                     uint32_t width, uint32_t round) {
  if (!width || width > lane_elements || lane >= lanes)
    throw std::invalid_argument("invalid P2 CPU verify step");
  const auto offset = lane_offset(lane);
  for (uint32_t i = 0; i < width; ++i)
    output[offset + i] =
        output[offset + i] + (input[offset + i] ^ step_operand(round, i));
}

template <size_t N>
void initialize(std::array<uint32_t, N> &input,
                std::array<uint32_t, N> &output) {
  static_assert(N == total_elements);
  for (uint32_t lane = 0; lane < lanes; ++lane)
    for (uint32_t i = 0; i < lane_elements; ++i) {
      const auto at = lane_offset(lane) + i;
      input[at] = input_at(lane, i);
      output[at] = initial_output_at(lane, i);
    }
}

inline void reference_chain(std::span<const uint32_t> input,
                            std::span<uint32_t> output, const VerifyCase &c) {
  for (size_t step = 0; step < chain_steps; ++step)
    step_cpu(input, output, c.lane, c.width, round_value(step));
}

inline void reference(std::span<const uint32_t> input,
                      std::span<uint32_t> output, uint64_t iterations) {
  for (uint64_t iteration = 0; iteration < iterations; ++iteration)
    reference_chain(input, output, cases[size_t(iteration % cases.size())]);
}

struct Percentiles {
  double p50 = 0, p95 = 0, p99 = 0, mean = 0;
};
inline double percentile_sorted(const std::vector<double> &sorted,
                                double quantile) {
  if (sorted.empty())
    throw std::invalid_argument("empty percentile input");
  const double position = quantile * double(sorted.size() - 1);
  const auto low = size_t(position);
  const auto high = std::min(low + 1, sorted.size() - 1);
  const double fraction = position - double(low);
  return sorted[low] * (1.0 - fraction) + sorted[high] * fraction;
}
inline Percentiles percentiles(std::vector<double> values) {
  if (values.empty())
    throw std::invalid_argument("empty benchmark sample set");
  double sum = 0;
  for (const double value : values)
    sum += value;
  std::sort(values.begin(), values.end());
  return {percentile_sorted(values, 0.50), percentile_sorted(values, 0.95),
          percentile_sorted(values, 0.99), sum / double(values.size())};
}

inline constexpr bool workload_model_valid() {
  for (const auto &c : cases)
    if (c.lane >= lanes || !c.width || c.width > max_width)
      return false;
  for (size_t step = 0; step < chain_steps; ++step)
    if (round_value(step) == round_value(step + 1 == chain_steps ? 0 : step + 1) &&
        chain_steps != 1)
      return false;
  return true;
}
static_assert(workload_model_valid());

} // namespace p2work
