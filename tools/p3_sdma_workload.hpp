#pragma once
#include <cstdint>

namespace p3work {
inline constexpr unsigned threads = 64;
inline constexpr unsigned groups = 64;
inline constexpr unsigned words = groups * threads;
inline constexpr unsigned bytes = words * sizeof(uint32_t);

#ifdef __HIPCC__
__host__ __device__
#endif
    constexpr uint32_t transform(uint32_t value, uint32_t index) {
  return (value ^ (index * 0x9e3779b9u)) * 1664525u + 1013904223u;
}
} // namespace p3work
