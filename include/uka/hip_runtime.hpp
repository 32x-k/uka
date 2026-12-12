#pragma once
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>

namespace uka {

struct GpuDeviceInfo {
    int id = -1;
    std::string name;
    std::string arch;
    int cu_count = 0;
    size_t vram_bytes = 0;
    bool integrated = false;
};

// Single zero-copy coherent pinned buffer visible directly to:
//   - Host CPU (Zen 5)
//   - Primary dGPU (R9700 / gfx1201) via OCuLink DMA / mapped pointer
//   - Helper iGPU (8060S / gfx1151) via zero-copy UMA direct access
struct SharedBuffer {
    void* host_ptr = nullptr;
    size_t bytes = 0;

    bool alloc(size_t nbytes, std::string& err);
    void free();
    ~SharedBuffer() { free(); }

    SharedBuffer() = default;
    SharedBuffer(const SharedBuffer&) = delete;
    SharedBuffer& operator=(const SharedBuffer&) = delete;
};

// Environment-specific Dual-GPU runtime:
//   primary = R9700 (gfx1201, 32 GiB GDDR6, OCuLink 7.2 GB/s)
//   helper  = 8060S (gfx1151, 96 GiB UMA, ~220 GB/s zero-copy)
class UkaRuntime {
public:
    UkaRuntime() = default;
    ~UkaRuntime();
    UkaRuntime(const UkaRuntime&) = delete;
    UkaRuntime& operator=(const UkaRuntime&) = delete;

    bool init(std::string& err, bool single_gpu = false);
    void shutdown();

    const GpuDeviceInfo& primary() const { return primary_; }
    const GpuDeviceInfo& helper() const { return helper_; }
    bool has_helper() const { return helper_.id >= 0; }

    hipStream_t primary_stream() const { return primary_stream_; }
    hipStream_t primary_xfer_stream() const { return primary_xfer_stream_; }
    hipStream_t helper_stream() const { return helper_stream_; }

    // Register an existing mmap'd host region so 8060S can read it zero-copy.
    bool register_uma_region(void* ptr, size_t bytes, std::string& err);
    void unregister_uma_region(void* ptr);

private:
    GpuDeviceInfo primary_{};
    GpuDeviceInfo helper_{};
    hipStream_t primary_stream_ = nullptr;
    hipStream_t primary_xfer_stream_ = nullptr;
    hipStream_t helper_stream_ = nullptr;
};

} // namespace uka
