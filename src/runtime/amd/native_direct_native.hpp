#pragma once

// N2-N4: the real DirectSink.
//
// `native_direct_exec.hpp` proves the binding and submission order without a
// GPU. This header is the other half: it consumes the same Binding and issues
// the operations on the process's own NativeQueue / NativeSdmaQueue /
// NativeFence objects, without decomposing them into HIP API calls. The shim
// remains the default path; this backend is opt-in and fail-closed.
//
// The class is deliberately small. It owns no VM, no allocator and no second
// registry: every queue, allocation and fence is a non-owning key supplied by
// the caller, and the caller keeps the producer lock and pins the resources for
// the whole submission, exactly as the N1 contract states.

#include "native_direct_exec.hpp"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace uka::amd::direct {

// The switch is read once per process by the integration point. A value other
// than "1" keeps the existing path, so a typo cannot silently enable the direct
// path.
inline bool native_direct_enabled() {
  const char *value = std::getenv("UKA_NATIVE_DIRECT");
  return value && std::string_view(value) == "1";
}

// Fill a kernarg segment from the explicit argument blobs in HSACO metadata
// order, then the hidden HIP fields from the launch geometry. The convention is
// the one the shim already uses for hipLaunchKernel; a mismatch is a binding
// error, never a zero-filled guess.
inline std::optional<std::vector<std::byte>>
pack_arguments(const KernelImage &image,
               std::span<const std::vector<std::byte>> explicit_args,
               std::array<uint32_t, 3> groups,
               std::array<uint32_t, 3> threads, uint32_t dynamic_lds = 0) {
  if (!image.kernarg_size || image.kernarg_size > 4096)
    return {};
  for (uint32_t i = 0; i < 3; ++i)
    if (!groups[i] || !threads[i] || threads[i] > 0xffff)
      return {};
  std::vector<std::byte> packed(image.kernarg_size);
  size_t next = 0;
  const auto write = [&](size_t offset, size_t size, const void *source) {
    if (offset > packed.size() || size > packed.size() - offset)
      return false;
    if (source)
      std::memcpy(packed.data() + offset, source, size);
    return true;
  };
  const auto write_u16 = [&](size_t offset, uint16_t value) {
    return write(offset, sizeof value, &value);
  };
  const auto write_u32 = [&](size_t offset, uint32_t value) {
    return write(offset, sizeof value, &value);
  };
  for (const auto &arg : image.arguments) {
    if (arg.offset > packed.size() || arg.size > packed.size() - arg.offset)
      return {};
    if (!arg.hidden) {
      if (next >= explicit_args.size() ||
          explicit_args[next].size() != arg.size)
        return {};
      if (!write(arg.offset, arg.size, explicit_args[next].data()))
        return {};
      ++next;
      continue;
    }
    bool ok = true;
    if (arg.kind == "hidden_block_count_x")
      ok = write_u32(arg.offset, groups[0]);
    else if (arg.kind == "hidden_block_count_y")
      ok = write_u32(arg.offset, groups[1]);
    else if (arg.kind == "hidden_block_count_z")
      ok = write_u32(arg.offset, groups[2]);
    else if (arg.kind == "hidden_group_size_x")
      ok = write_u16(arg.offset, uint16_t(threads[0]));
    else if (arg.kind == "hidden_group_size_y")
      ok = write_u16(arg.offset, uint16_t(threads[1]));
    else if (arg.kind == "hidden_group_size_z")
      ok = write_u16(arg.offset, uint16_t(threads[2]));
    else if (arg.kind == "hidden_grid_dims")
      ok = write_u16(arg.offset,
                     uint16_t(1 + (groups[1] * threads[1] != 1) +
                              (groups[2] * threads[2] != 1)));
    else if (arg.kind == "hidden_dynamic_lds_size")
      ok = write_u32(arg.offset, dynamic_lds);
    // Remainder and global offsets stay zero, like the shim's convention.
    if (!ok)
      return {};
  }
  if (next != explicit_args.size() ||
      next != image.explicit_argument_count)
    return {};
  return packed;
}

struct NativeQueueRef {
  Compute handle;
  NativeQueue *queue = nullptr;
  // The device whose VM also maps this queue's completion page. Only needed
  // when a consumer on the other device waits on this queue.
  std::optional<Device> fence_peer;
};

struct NativeSdmaRef {
  Sdma handle;
  NativeSdmaQueue *queue = nullptr;
  std::optional<Device> fence_peer;
};

struct NativeAllocationRef {
  Memory facts;
  NativeAllocation *allocation = nullptr;
};

struct NativeFenceRef {
  Fence handle;
};

// One step's exact launch binding. `pack` returns the complete kernarg segment
// for the operation, so the backend never guesses an argument or a geometry.
struct DirectLaunch {
  uint64_t kernel_id = 0;
  const KernelImage *image = nullptr;
  std::array<uint32_t, 3> groups{1, 1, 1};
  std::array<uint32_t, 3> threads{1, 1, 1};
  std::function<std::optional<std::vector<std::byte>>(const Dispatch &)> pack;
};

class NativeDirectBackend final : public DirectSink {
public:
  NativeDirectBackend(Owner hot, Owner cold, s::Ticket ticket,
                      uint64_t allocation_epoch,
                      std::span<const NativeQueueRef> compute,
                      std::span<const NativeSdmaRef> sdma,
                      std::span<const NativeAllocationRef> allocations,
                      std::span<const NativeFenceRef> fences,
                      std::span<const DirectLaunch> launches,
                      std::chrono::milliseconds timeout =
                          std::chrono::milliseconds(5000))
      : hot_(hot), cold_(cold), ticket_(ticket),
        allocation_epoch_(allocation_epoch), compute_(compute.begin(),
                                                      compute.end()),
        sdma_(sdma.begin(), sdma.end()),
        allocations_(allocations.begin(), allocations.end()),
        fences_(fences.begin(), fences.end()),
        launches_(launches.begin(), launches.end()), timeout_(timeout) {
    if (!native_direct_enabled())
      throw std::runtime_error("UKA_NATIVE_DIRECT is not enabled");
    if (!hot_.context || !hot_.epoch || hot_.device != Device::R9700 ||
        !cold_.context || !cold_.epoch || cold_.device != Device::Igpu ||
        !ticket_.session || !ticket_.epoch || !allocation_epoch_ ||
        !timeout_.count())
      throw std::invalid_argument("invalid native direct backend identity");
    for (const auto &q : compute_)
      if (!q.queue || !gpu(q.handle.owner.device) ||
          !q.handle.owner.context || !q.handle.id || !q.handle.epoch)
        throw std::invalid_argument("invalid native compute queue");
    for (const auto &q : sdma_)
      if (!q.queue || !gpu(q.handle.owner.device) ||
          !q.handle.owner.context || !q.handle.id || !q.handle.epoch)
        throw std::invalid_argument("invalid native SDMA queue");
    for (const auto &a : allocations_)
      if (!a.allocation || !a.facts.allocation.valid() ||
          !a.facts.va || !a.facts.retired)
        throw std::invalid_argument("invalid native allocation");
    for (const auto &f : fences_)
      if (!gpu(f.handle.owner.device) || !f.handle.owner.context ||
          !f.handle.id || !f.handle.epoch)
        throw std::invalid_argument("invalid native fence slot");
  }

  // N5: a model section appends to a queue that is already carrying the
  // previous layer's work, so requiring a drained FIFO would refuse every
  // section of a pipelined run. Readiness then means the handle's identity and
  // generation are current: the section's commands are ordered behind what the
  // queue already holds, and every fence slot it publishes is fresh. Opt-in, so
  // the N2-N4 contract (a drained queue) stays the default.
  void admit_inflight_queues(bool admit) { admit_inflight_ = admit; }

  // The fence of the last copy this backend issued on `handle`. A caller that
  // keeps the section asynchronous hands this to the surrounding stream instead
  // of waiting for it.
  std::optional<NativeFence> last_sdma(Sdma handle) const {
    const auto it = sdma_last_.find(key(handle));
    if (it == sdma_last_.end())
      return std::nullopt;
    return it->second;
  }

  // Context interface. bind_direct() calls these while it validates the plan;
  // none of them mutate the queues or the allocation table.
  bool current(s::Ticket ticket) const { return ticket == ticket_; }
  Owner device(Device d) const {
    return d == Device::R9700 ? hot_ : d == Device::Igpu ? cold_ : Owner{};
  }
  bool ready(Compute handle) const {
    const auto *ref = find(compute_, handle);
    if (!ref)
      return false;
    return admit_inflight_ || queue_drained(ref->queue->stats());
  }
  bool ready(Sdma handle) const {
    const auto *ref = find(sdma_, handle);
    if (!ref)
      return false;
    const auto last = sdma_last_.find(key(handle));
    return last == sdma_last_.end() || ref->queue->complete(last->second);
  }
  bool ready(Fence handle) const {
    return find(fences_, handle) && !issued_.contains(key(handle));
  }
  const Memory *memory(uint64_t id) const {
    for (const auto &a : allocations_)
      if (a.facts.allocation.id == id)
        return &a.facts;
    return nullptr;
  }
  bool launch(const u1::Subplan &plan, const Dispatch &op) const {
    (void)plan;
    if (op.step >= launches_.size())
      return false;
    const auto &l = launches_[op.step];
    if (!l.image || l.kernel_id != op.kernel || !l.pack)
      return false;
    try {
      const auto args = l.pack(op);
      return args && args->size() == l.image->kernarg_size;
    } catch (...) {
      return false;
    }
  }
  bool transfer(const Copy &op) const {
    if (!find(sdma_, op.queue) || op.queue.owner != op.source.owner)
      return false;
    const auto *source = allocation(op.source.view.allocation.id);
    const auto *destination = allocation(op.destination.view.allocation.id);
    if (!source || !destination)
      return false;
    const auto device_index = size_t(op.queue.owner.device);
    if (!source->facts.mapped[device_index] ||
        !destination->facts.mapped[device_index])
      return false;
    const auto source_bytes = op.source.view.payload();
    const auto destination_bytes = op.destination.view.payload();
    return source_bytes && destination_bytes &&
           op.bytes == *source_bytes && op.bytes == *destination_bytes;
  }
  bool visible(Fence slot, const Queue &from, const Queue &to) const {
    if (!find(fences_, slot))
      return false;
    const auto from_owner =
        std::visit([](const auto &h) { return h.owner; }, from);
    const auto to_owner = std::visit([](const auto &h) { return h.owner; }, to);
    if (slot.owner != from_owner)
      return false;
    if (from_owner == to_owner)
      return true;
    // Cross-device: the signalling queue must have published its completion
    // page into the waiting device's VM.
    if (auto *c = std::get_if<Compute>(&from)) {
      const auto *ref = find(compute_, *c);
      return ref && ref->fence_peer &&
             *ref->fence_peer == to_owner.device;
    }
    if (auto *s = std::get_if<Sdma>(&from)) {
      const auto *ref = find(sdma_, *s);
      return ref && ref->fence_peer &&
             *ref->fence_peer == to_owner.device;
    }
    return false;
  }

  // DirectSink. Every failure is reported before the command is issued; an
  // exception from the queue is converted to SinkFailure so the caller stops
  // and quarantines instead of continuing.
  bool dispatch(const Dispatch &op) override {
    const auto *ref = find(compute_, op.queue);
    if (!ref || op.step >= launches_.size())
      return fail("unknown compute queue or step");
    const auto &l = launches_[op.step];
    if (!l.image || l.kernel_id != op.kernel || !l.pack)
      return fail("launch binding does not match the dispatch");
    std::optional<std::vector<std::byte>> args;
    try {
      args = l.pack(op);
    } catch (const std::exception &e) {
      return fail(e.what());
    } catch (...) {
      return fail("kernarg pack failed");
    }
    if (!args || args->size() != l.image->kernarg_size)
      return fail("kernarg segment does not match the kernel image");
    try {
      const auto fence = ref->queue->submit_bytes(*l.image, *args, l.groups,
                                                  l.threads, timeout_);
      compute_last_[key(ref->handle)] = fence;
      ++stats_.dispatches;
      return true;
    } catch (const std::exception &e) {
      return fail(e.what());
    }
  }
  bool copy(const Copy &op) override {
    const auto *ref = find(sdma_, op.queue);
    const auto *source = allocation(op.source.view.allocation.id);
    const auto *destination = allocation(op.destination.view.allocation.id);
    if (!ref || !source || !destination)
      return fail("unknown SDMA queue or allocation");
    try {
      NativeFence dependency;
      const auto pending = sdma_wait_.find(key(ref->handle));
      if (pending != sdma_wait_.end()) {
        dependency = pending->second;
        sdma_wait_.erase(pending);
      }
      const auto fence = ref->queue->copy(
          *source->allocation, op.source.view.offset, *destination->allocation,
          op.destination.view.offset, op.bytes, dependency, timeout_);
      sdma_pending_[key(ref->handle)].push_back(fence);
      sdma_last_[key(ref->handle)] = fence;
      ++stats_.copies;
      return true;
    } catch (const std::exception &e) {
      return fail(e.what());
    }
  }
  bool signal(const Queue &queue, Fence slot) override {
    if (!find(fences_, slot) || issued_.contains(key(slot)))
      return fail("fence slot is unknown or already published");
    NativeFence fence;
    if (auto *c = std::get_if<Compute>(&queue)) {
      const auto *ref = find(compute_, *c);
      if (!ref)
        return fail("unknown compute queue");
      const auto last = ref->queue->last_submitted();
      if (!last)
        return fail("compute queue has no publication to signal");
      try {
        fence = ref->queue->published_fence(last);
      } catch (const std::exception &e) {
        return fail(e.what());
      }
    } else {
      const auto *ref = find(sdma_, std::get<Sdma>(queue));
      if (!ref)
        return fail("unknown SDMA queue");
      auto pending = sdma_pending_.find(key(ref->handle));
      if (pending == sdma_pending_.end() || pending->second.empty())
        return fail("SDMA queue has no copy to signal");
      // A signal publishes the queue's latest submission; earlier copies on the
      // same FIFO are covered by it.
      fence = pending->second.back();
      pending->second.clear();
    }
    issued_.emplace(key(slot), Issued{slot, fence});
    ++stats_.signals;
    return true;
  }
  bool wait(const Queue &queue, Fence slot) override {
    const auto issued = issued_.find(key(slot));
    if (issued == issued_.end() || !(issued->second.handle == slot))
      return fail("fence slot has not been published");
    try {
      if (auto *c = std::get_if<Compute>(&queue)) {
        const auto *ref = find(compute_, *c);
        if (!ref)
          return fail("unknown compute queue");
        const auto fence =
            ref->queue->submit_wait(issued->second.fence, timeout_);
        compute_last_[key(ref->handle)] = fence;
      } else {
        const auto *ref = find(sdma_, std::get<Sdma>(queue));
        if (!ref)
          return fail("unknown SDMA queue");
        if (sdma_wait_.contains(key(ref->handle)))
          return fail("SDMA queue already carries a dependency");
        sdma_wait_.emplace(key(ref->handle), issued->second.fence);
      }
      ++stats_.waits;
      return true;
    } catch (const std::exception &e) {
      return fail(e.what());
    }
  }

  // Wait for the work this backend issued, one queue at a time. This is not the
  // shim's global drain: no other queue and no other device is touched.
  bool retire() {
    try {
      for (const auto &ref : compute_) {
        const auto last = compute_last_.find(key(ref.handle));
        if (last != compute_last_.end())
          ref.queue->wait(last->second, timeout_);
      }
      for (const auto &ref : sdma_) {
        const auto last = sdma_last_.find(key(ref.handle));
        if (last != sdma_last_.end())
          ref.queue->wait(last->second, timeout_);
      }
      ++stats_.retire_waits;
      return true;
    } catch (const std::exception &e) {
      return fail(e.what());
    }
  }

  struct Stats {
    uint64_t dispatches = 0, copies = 0, signals = 0, waits = 0;
    uint64_t retire_waits = 0;
    // The direct path never calls a cross-device drain. Kept explicit so a
    // report can say zero instead of implying it.
    uint64_t global_drains = 0;
  };
  Stats stats() const { return stats_; }
  const std::string &last_error() const { return last_error_; }

private:
  // Queue and fence ids are only unique within one owner, so the maps key on
  // (device, id). A hot and a cold queue may legitimately share an id.
  struct Key {
    Device device;
    uint64_t id;
    bool operator==(const Key &) const = default;
  };
  struct KeyHash {
    size_t operator()(const Key &k) const noexcept {
      return std::hash<uint64_t>{}(k.id) ^ (size_t(k.device) << 32);
    }
  };
  template <class T>
  using Keyed = std::unordered_map<Key, T, KeyHash>;
  template <class T>
  static Key key(const Handle<T> &h) {
    return {h.owner.device, h.id};
  }

  struct Issued {
    Fence handle;
    NativeFence fence;
  };

  template <class Ref, class Handle>
  static const Ref *find(const std::vector<Ref> &refs, const Handle &handle) {
    for (const auto &ref : refs)
      if (ref.handle == handle)
        return &ref;
    return nullptr;
  }
  const NativeAllocationRef *allocation(uint64_t id) const {
    for (const auto &a : allocations_)
      if (a.facts.allocation.id == id)
        return &a;
    return nullptr;
  }
  bool fail(const std::string &message) {
    last_error_ = message;
    return false;
  }

  Owner hot_, cold_;
  s::Ticket ticket_;
  uint64_t allocation_epoch_;
  std::vector<NativeQueueRef> compute_;
  std::vector<NativeSdmaRef> sdma_;
  std::vector<NativeAllocationRef> allocations_;
  std::vector<NativeFenceRef> fences_;
  std::vector<DirectLaunch> launches_;
  std::chrono::milliseconds timeout_;
  bool admit_inflight_ = false;
  Keyed<uint64_t> compute_last_;
  Keyed<NativeFence> sdma_last_;
  Keyed<NativeFence> sdma_wait_;
  Keyed<std::deque<NativeFence>> sdma_pending_;
  Keyed<Issued> issued_;
  Stats stats_;
  std::string last_error_;
};

} // namespace uka::amd::direct
