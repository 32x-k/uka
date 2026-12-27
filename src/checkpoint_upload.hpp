#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#include <hip/hip_runtime_api.h>

namespace uka::engine_detail {

// Fill one pinned slice while the previous upload runs. The pages of a
// checkpoint are separate host allocations, but adjacent dirty pages in
// the same KV head form one contiguous range on the device.
class CheckpointUpload {
public:
    CheckpointUpload(uint8_t* stage, size_t stage_bytes, hipStream_t stream)
        : stage_(stage), slice_bytes_(stage_bytes / 2), stream_(stream) {}
    CheckpointUpload(const CheckpointUpload&) = delete;
    CheckpointUpload& operator=(const CheckpointUpload&) = delete;

    ~CheckpointUpload() {
        // A failed restore may already have submitted part of a slice.
        if (submitted_) (void)hipStreamSynchronize(stream_);
        for (auto event : ready_)
            if (event) (void)hipEventDestroy(event);
    }

    hipError_t copy(void* base, size_t offset, const uint8_t* src, size_t bytes) {
        if (!slice_bytes_ || bytes > SIZE_MAX - offset) return hipErrorInvalidValue;
        while (bytes) {
            if (!used_) {
                auto& event = ready_[next_];
                auto status = event ? hipEventSynchronize(event)
                                    : hipEventCreateWithFlags(&event, hipEventDisableTiming);
                if (status != hipSuccess) return status;
            }
            const size_t count = std::min(slice_bytes_ - used_, bytes);
            std::memcpy(stage_ + next_ * slice_bytes_ + used_, src, count);
            if (!ranges_.empty() && ranges_.back().base == base &&
                ranges_.back().offset + ranges_.back().bytes == offset)
                ranges_.back().bytes += count;
            else
                ranges_.push_back({static_cast<uint8_t*>(base), offset, count});
            used_ += count;
            offset += count;
            src += count;
            bytes -= count;
            if (used_ == slice_bytes_) {
                if (auto st = submit(); st != hipSuccess) return st;
            }
        }
        return hipSuccess;
    }

    hipError_t finish() {
        if (used_) {
            if (auto st = submit(); st != hipSuccess) return st;
        }
        if (!submitted_) return hipSuccess;
        const auto status = hipStreamSynchronize(stream_);
        if (status == hipSuccess) submitted_ = false;
        return status;
    }

private:
    hipError_t submit() {
        const auto* src = stage_ + next_ * slice_bytes_;
        for (const auto& range : ranges_) {
            auto status = hipMemcpyAsync(range.base + range.offset, src, range.bytes,
                                         hipMemcpyHostToDevice, stream_);
            if (status != hipSuccess) return status;
            submitted_ = true;
            src += range.bytes;
        }
        if (auto st = hipEventRecord(ready_[next_], stream_); st != hipSuccess) return st;
        ranges_.clear();
        used_ = 0;
        next_ ^= 1;
        return hipSuccess;
    }

    struct Range {
        uint8_t* base;
        size_t offset, bytes;
    };
    uint8_t* stage_;
    size_t slice_bytes_;
    hipStream_t stream_;
    hipEvent_t ready_[2]{};
    size_t next_ = 0;
    size_t used_ = 0;
    std::vector<Range> ranges_;
    bool submitted_ = false;
};

} // namespace uka::engine_detail
