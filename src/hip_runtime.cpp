#include "uka/hip_runtime.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace uka {

bool SharedBuffer::alloc(size_t nbytes, std::string& err) {
    free();
    if (nbytes == 0) return true;
    // hipHostMallocMapped | hipHostMallocCoherent gives a single zero-copy buffer
    // directly visible to CPU, R9700 (via OCuLink), and 8060S (via UMA).
    hipError_t st = hipHostMalloc(&host_ptr, nbytes,
                                  hipHostMallocMapped | hipHostMallocCoherent);
    if (st != hipSuccess) {
        err = std::string("hipHostMalloc failed: ") + hipGetErrorString(st);
        host_ptr = nullptr;
        return false;
    }
    if (const char* fe = std::getenv("UKA_ALLOC_FILL"); fe && std::atoi(fe) >= 0) {
        const char* t255 = std::getenv("UKA_ALLOC_FILL255");
        std::memset(host_ptr, t255 && std::strstr("shared_buf", t255) ? 255 : std::atoi(fe), nbytes);
    }
    if (std::getenv("UKA_ALLOC_LOG"))
        std::fprintf(stderr, "[alloc] SharedBuffer %zu bytes @%p mod256=%zu\n",
                     nbytes, host_ptr, reinterpret_cast<uintptr_t>(host_ptr) & 255);
    bytes = nbytes;
    return true;
}

void SharedBuffer::free() {
    if (host_ptr) {
        hipHostFree(host_ptr);
        host_ptr = nullptr;
        bytes = 0;
    }
}

UkaRuntime::~UkaRuntime() {
    shutdown();
}

bool UkaRuntime::init(std::string& err, bool single_gpu) {
    shutdown();

    int count = 0;
    hipError_t st = hipGetDeviceCount(&count);
    if (st != hipSuccess || count <= 0) {
        err = std::string("No ROCm/HIP GPU detected: ") + hipGetErrorString(st);
        return false;
    }

    // Identify R9700 (discrete gfx1201) as primary and 8060S (integrated gfx1151) as helper.
    for (int i = 0; i < count; ++i) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, i) != hipSuccess) continue;

        GpuDeviceInfo info{};
        info.id = i;
        info.name = prop.name;
        info.arch = prop.gcnArchName;
        info.cu_count = prop.multiProcessorCount;
        info.vram_bytes = prop.totalGlobalMem;
        info.integrated = (prop.integrated != 0) || (info.arch.find("gfx1151") != std::string::npos);

        if (!info.integrated && (primary_.id < 0 || info.vram_bytes > primary_.vram_bytes)) {
            primary_ = info;
        } else if (info.integrated && helper_.id < 0) {
            helper_ = info;
        }
    }

    // Fallback if only one GPU is present
    if (primary_.id < 0 && helper_.id >= 0) {
        primary_ = helper_;
        helper_ = GpuDeviceInfo{};
    }
    if (primary_.id < 0) {
        err = "Failed to select primary GPU";
        return false;
    }

    if (single_gpu) helper_ = GpuDeviceInfo{};
    st = hipSetDevice(primary_.id);
    if (st != hipSuccess) {
        err = std::string("hipSetDevice(primary) failed: ") + hipGetErrorString(st);
        return false;
    }
    st = hipStreamCreateWithFlags(&primary_stream_, hipStreamNonBlocking);
    if (st != hipSuccess) {
        err = std::string("hipStreamCreate(primary) failed: ") + hipGetErrorString(st);
        return false;
    }
    st = hipStreamCreateWithFlags(&primary_xfer_stream_, hipStreamNonBlocking);
    if (st != hipSuccess) {
        err = std::string("hipStreamCreate(primary_xfer) failed: ") + hipGetErrorString(st);
        return false;
    }

    if (helper_.id >= 0) {
        st = hipSetDevice(helper_.id);
        if (st != hipSuccess) {
            err = std::string("hipSetDevice(helper) failed: ") + hipGetErrorString(st);
            return false;
        }
        st = hipStreamCreateWithFlags(&helper_stream_, hipStreamNonBlocking);
        if (st != hipSuccess) {
            err = std::string("hipStreamCreate(helper) failed: ") + hipGetErrorString(st);
            return false;
        }
        hipSetDevice(primary_.id);
    }

    return true;
}

void UkaRuntime::shutdown() {
    if (helper_stream_) {
        hipSetDevice(helper_.id);
        hipStreamDestroy(helper_stream_);
        helper_stream_ = nullptr;
    }
    if (primary_xfer_stream_) {
        hipSetDevice(primary_.id);
        hipStreamDestroy(primary_xfer_stream_);
        primary_xfer_stream_ = nullptr;
    }
    if (primary_stream_) {
        hipSetDevice(primary_.id);
        hipStreamDestroy(primary_stream_);
        primary_stream_ = nullptr;
    }
    primary_ = GpuDeviceInfo{};
    helper_ = GpuDeviceInfo{};
}

bool UkaRuntime::register_uma_region(void* ptr, size_t bytes, std::string& err) {
    if (!ptr || bytes == 0) return true;
    hipError_t st = hipHostRegister(ptr, bytes, hipHostRegisterMapped | hipHostRegisterReadOnly);
    if (st != hipSuccess) {
        err = std::string("hipHostRegister failed: ") + hipGetErrorString(st);
        return false;
    }
    return true;
}

void UkaRuntime::unregister_uma_region(void* ptr) {
    if (ptr) {
        hipHostUnregister(ptr);
    }
}

} // namespace uka
