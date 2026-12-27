#pragma once
#include "kernels.hpp"
#include <algorithm>
#include <array>
#include <istream>
#include <vector>

namespace nano {

struct WeightTarget {
  int device = -1;
  const void *owner = nullptr;
  byte *ptr = nullptr;
  hipStream_t stream = nullptr;
};

// One portable pinned allocation, two halves. A hot expert has two
// destinations. Both copies must retire before the CPU reuses their half.
class WeightUpload {
public:
  using Targets = std::array<WeightTarget, 2>;

private:
  static constexpr size_t slot = size_t(16) << 20;
  byte *data = nullptr;
  Targets targets{}, pending{};
  size_t offset = 0, used = 0;

  struct PendingRead {
    std::istream *in;
    std::streamoff source;
    Targets dst;
    size_t bytes;
    bool *finite_scales;
  };
  std::vector<PendingRead> saved[2];
  size_t totals[2]{};

  static void fill(std::istream &in, byte *buf, size_t n, bool *finite) {
    in.read(reinterpret_cast<char *>(buf), std::streamsize(n));
    require(bool(in));
    if (finite) {
      require(!(n % 2) && !(uintptr_t(buf) % 2));
      const auto *bits = reinterpret_cast<const uint16_t *>(buf);
      for (size_t i = 0; i < n / 2; ++i)
        *finite &= (bits[i] & 0x7c00) != 0x7c00;
    }
  }

  // Schedule by destination only after all tensor addresses are fixed. Give
  // the primary and the peer-only reads a proportional share of each half.
  // A mirrored read remains one host range with two GPU consumers.
  void flush_saved() {
    const size_t total = totals[0] + totals[1];
    if (!total)
      return;
    struct Copy {
      WeightTarget to;
      size_t from, bytes;
    };
    std::vector<Copy> copies[2];
    const size_t blocks = (total + slot - 1) / slot;
    const size_t per_block = (totals[0] + blocks - 1) / blocks;
    const size_t primary = std::min(slot, (per_block + 255) & ~size_t(255));
    size_t next[2]{};
    while (totals[0] || totals[1]) {
      size_t at = 0;
      for (int g = 0; g < 2; ++g) {
        const size_t share = g ? slot - at : primary;
        size_t left = std::min(share, totals[g]);
        while (left) {
          auto &read = saved[g][next[g]];
          size_t n = std::min(left, read.bytes);
          read.in->seekg(read.source);
          fill(*read.in, data + offset + at, n, read.finite_scales);
          for (int d = 0; d < 2; ++d) {
            auto &dst = read.dst[d];
            if (!dst.ptr)
              continue;
            auto &v = copies[d];
            if (!v.empty() && v.back().to.owner == dst.owner &&
                v.back().to.ptr + v.back().bytes == dst.ptr &&
                v.back().from + v.back().bytes == at)
              v.back().bytes += n;
            else
              v.push_back({dst, at, n});
            dst.ptr += n;
          }
          read.source += n;
          read.bytes -= n;
          next[g] += !read.bytes;
          at += n;
          left -= n;
          totals[g] -= n;
        }
      }
      wait();
      for (int d = 0; d < 2; ++d) {
        auto &v = copies[d];
        if (v.empty())
          continue;
        HIP(hipSetDevice(v[0].to.device));
        for (auto &c : v) {
          HIP(hipMemcpyAsync(c.to.ptr, data + offset + c.from, c.bytes,
                             hipMemcpyHostToDevice, c.to.stream));
          pending[d] = c.to;
        }
        v.clear();
      }
      offset = slot - offset;
    }
    saved[0].clear();
    saved[1].clear();
    consumers = {};
  }

  Targets consumers{};

  void wait() {
    for (auto &t : pending) {
      if (!t.ptr)
        continue;
      HIP(hipSetDevice(t.device));
      HIP(hipStreamSynchronize(t.stream));
      t = {};
    }
  }
  void submit() {
    if (!used)
      return;
    wait();
    for (size_t i = 0; i < targets.size(); ++i) {
      auto t = targets[i];
      if (!t.ptr)
        continue;
      HIP(hipSetDevice(t.device));
      HIP(hipMemcpyAsync(t.ptr, data + offset, used, hipMemcpyHostToDevice,
                         t.stream));
      pending[i] = t;
    }
    offset = slot - offset;
    used = 0;
  }

  bool adjacent(const Targets &next) const {
    for (size_t i = 0; i < targets.size(); ++i) {
      const auto &a = targets[i], &b = next[i];
      if (a.device != b.device || a.owner != b.owner || a.stream != b.stream ||
          (a.ptr ? a.ptr + used : nullptr) != b.ptr)
        return false;
    }
    return true;
  }

public:
  WeightUpload() { HIP(hipHostMalloc(&data, 2 * slot, hipHostMallocPortable)); }
  WeightUpload(const WeightUpload &) = delete;
  WeightUpload &operator=(const WeightUpload &) = delete;
  ~WeightUpload() {
    // Drain outstanding copies even after a failed read. Do not submit
    // anything from a partially filled slot on the exception path.
    wait();
    HIP(hipHostFree(data));
  }

  void read(std::istream &in, Targets dst, size_t bytes,
            bool *finite_scales = nullptr) {
    require(!totals[0] && !totals[1] && (dst[0].ptr || dst[1].ptr));
    if (used && !adjacent(dst))
      submit();
    while (bytes) {
      if (!used)
        targets = dst;
      size_t n = std::min(bytes, slot - used);
      byte *buf = data + offset + used;
      fill(in, buf, n, finite_scales);
      bytes -= n;
      used += n;
      for (auto &t : dst)
        if (t.ptr)
          t.ptr += n;
      if (used == slot)
        submit();
    }
  }
  // Checkpoint streams, target buffers and the optional flag must remain
  // alive through finish(). Destination ranges must be disjoint.
  // A half can have multiple ranges per stream, but only one stream per GPU.
  void enqueue(std::istream &in, std::streamoff pos, Targets dst, size_t bytes,
               bool *finite = nullptr) {
    require(!used && (dst[0].ptr || dst[1].ptr) && bytes && pos >= 0);
    for (int d = 0; d < 2; ++d) {
      const auto &t = dst[d];
      if (!t.ptr)
        continue;
      auto &c = consumers[d];
      require(t.owner && t.device >= 0 &&
              (!c.ptr || (c.device == t.device && c.stream == t.stream)));
      c = t;
    }
    int g = dst[0].ptr ? 0 : 1;
    saved[g].push_back({&in, pos, dst, bytes, finite});
    totals[g] += bytes;
  }

  void finish() {
    flush_saved();
    submit();
    wait();
  }
};

} // namespace nano
