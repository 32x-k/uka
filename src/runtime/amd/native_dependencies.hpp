#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace uka::amd::detail {
enum class Placement { unknown, local_vram, host, shared };
enum class Producer { unknown, acquired, compute, cpu, sdma, peer };
enum class Access { read, write, modify };

struct Region {
  uint64_t base, bytes;
  Access access;
  Placement placement;
  // 'acquired' denotes an input covered by the batch's full opening acquire.
  // Later overlapping writes in this queue take precedence over that baseline.
  Producer source;
  bool reads() const { return access != Access::write; }
  bool writes() const { return access != Access::read; }
};

struct Boundary {
  bool acquire = true;
  bool flush = true;
  bool raw = false, waw = false, war = false;
  Producer writer = Producer::unknown;
};

// Fences carry an engine and the GPU owning the timeline. Neither a local
// SDMA completion nor a foreign GPU's fence proves shader cache visibility.
constexpr Boundary fence_boundary(uint32_t owner, uint32_t consumer, Producer engine) {
  Boundary b;
  b.writer = owner == consumer ? engine : Producer::peer;
  return b;
}

struct DependencyStats {
  uint64_t optimized = 0, fallback = 0, skipped_acquires = 0, skipped_flushes = 0;
  uint64_t sdma = 0, peer = 0, cpu = 0;
  void add(const DependencyStats &s) {
    optimized += s.optimized;
    fallback += s.fallback;
    skipped_acquires += s.skipped_acquires;
    skipped_flushes += s.skipped_flushes;
    sdma += s.sdma;
    peer += s.peer;
    cpu += s.cpu;
  }
  void record(Boundary b) {
    sdma += b.writer == Producer::sdma;
    peer += b.writer == Producer::peer;
    cpu += b.writer == Producer::cpu;
    if (b.acquire && b.flush)
      ++fallback;
    else
      ++optimized;
    skipped_acquires += !b.acquire;
    skipped_flushes += !b.flush;
  }
};

// Scope is one unpublished IB. All CPU writes to code and kernargs precede
// its doorbell and first full acquire. A wait, SDMA publication, event, or
// external queue handoff closes the IB. Never carry proof across that cut.
class Dependencies {
  std::array<Region, 16 * 4> history{};
  size_t used = 0;
  uint32_t gpu = 0, queue = 0;

public:
  void reset() { used = 0; }

  Boundary next(uint32_t device, uint32_t id, std::span<const Region> regions) {
    Boundary b;
    if (device != gpu || id != queue)
      reset();
    gpu = device;
    queue = id;
    if (regions.empty() || regions.size() > history.size() - used) {
      reset();
      return b;
    }
    for (auto r : regions) {
      if (!r.base || !r.bytes || r.bytes > UINT64_MAX - r.base ||
          r.placement != Placement::local_vram || r.source != Producer::acquired) {
        b.writer = r.source;
        reset();
        return b;
      }
      for (size_t i = 0; i < used; ++i) {
        const auto &p = history[i];
        if (p.base >= r.base + r.bytes || r.base >= p.base + p.bytes)
          continue;
        if (p.writes())
          b.writer = p.source;
        b.raw |= p.writes() && r.reads();
        b.waw |= p.writes() && r.writes();
        b.war |= p.reads() && r.writes();
      }
    }
    // A producer of overlapping data still requires the ABI's entire cache
    // sequence. A pure anti-dependency needs execution order only. Independent
    // waves may overlap. Keep every outstanding range, not just the last one.
    b.acquire = !used || b.raw || b.waw;
    b.flush = b.acquire || b.war;
    if (b.acquire)
      reset();
    for (auto r : regions) {
      if (r.writes())
        r.source = Producer::compute;
      history[used++] = r;
    }
    return b;
  }
};
} // namespace uka::amd::detail
