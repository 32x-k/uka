// Single-executor Glimmer worker. Kernel dispatch goes through ROCr AQL only.
// Built only with UKA_GLIMMER_AQL. The optional device-controlled
// program owns a second queue exclusively for one bounded submission.
// This implements the small host API subset used by the Glimmer executors.
// It deliberately has no dependency on the PM4 or HIP runtimes.
#include "hip_kernel_abi.hpp"
#include "glimmer_aql_steps.hpp"
#include <new>
#include <string_view>
#include <hip/hip_runtime_api.h>
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <span>
#include <utility>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

extern "C" void uka_native_memset_kernel(std::byte*, uint32_t, uint64_t);
extern "C" void uka_native_memcpy_kernel(std::byte*, const std::byte*, uint64_t);
extern "C" void uka_native_memcpy_2d_kernel(std::byte*, const std::byte*, uint64_t, uint64_t, uint64_t,
                                            uint64_t);
namespace {
using uka::amd::KernelImage;
using uka::amd::detail::extract_hsaco;
using uka::amd::detail::pack_kernel_arguments;

thread_local dim3 tls_config_grid{1, 1, 1}, tls_config_block{1, 1, 1};
thread_local size_t tls_config_shared = 0;
thread_local hipStream_t tls_config_stream = nullptr;
thread_local hipError_t last_error = hipSuccess;
thread_local char error_text[1024]{};
// Generated launch stubs do not necessarily inspect the return value.
// Persist a failed dispatch until the caller checks it or synchronizes.
thread_local bool launch_failed = false;
using Clock = std::chrono::steady_clock;
void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}
void hsa_checked(hsa_status_t code, const char* op) {
    if (code == HSA_STATUS_SUCCESS) return;
    const char* why = nullptr;
    (void)hsa_status_string(code, &why);
    throw std::runtime_error(std::string(op) + " " + (why ? why : "HSA failure"));
}
#define HS(call) hsa_checked((call), #call)
template <class Fn> hipError_t guarded(Fn&& fn) {
    try {
        fn();
        return hipSuccess;
    } catch (const std::exception& e) {
        std::snprintf(error_text, sizeof error_text, "AQL %s", e.what());
        std::fprintf(stderr, "%s\n", error_text);
        return last_error = hipErrorUnknown;
    }
}
[[noreturn]] void fatal(const char* why) {
    std::fprintf(stderr, "[aql] %s\n", why);
    std::fflush(stderr);
    std::_Exit(71);
}
struct Bundle {
    const void* data;
    std::unordered_map<const void*, std::string> names;
};
auto& bundles() {
    static std::unordered_map<void**, std::unique_ptr<Bundle>> map;
    return map;
}
struct Executable {
    std::vector<std::byte> body;
    std::unique_ptr<uka::amd::HsacoModule> parsed;
    hsa_executable_t exec{};
    hsa_code_object_reader_t reader{};
    void load(const void* src, hsa_agent_t agent, const char* arch) {
        body = extract_hsaco(src, arch);
        parsed = std::make_unique<uka::amd::HsacoModule>(body, arch);
        hsa_profile_t profile{};
        HS(hsa_agent_get_info(agent, HSA_AGENT_INFO_PROFILE, &profile));
        HS(hsa_code_object_reader_create_from_memory(body.data(), body.size(), &reader));
        HS(hsa_executable_create_alt(profile, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, nullptr,
                                     &exec));
        HS(hsa_executable_load_agent_code_object(exec, agent, reader, nullptr, nullptr));
        HS(hsa_executable_freeze(exec, nullptr));
    }
    ~Executable() {
        if (exec.handle) hsa_executable_destroy(exec);
        if (reader.handle) hsa_code_object_reader_destroy(reader);
    }
};
struct Kernel {
    KernelImage image;
    uint64_t object = 0;
    uint32_t lds = 0;
};
struct Command {
    hsa_kernel_dispatch_packet_t packet{};
    std::vector<std::byte> args;
};
struct Graph {
    std::vector<Command> items;
};
struct Agents {
    hsa_agent_t cpu{}, gpu{};
    char name[64]{};
    static hsa_status_t visit(hsa_agent_t agent, void* raw) {
        auto& a = *static_cast<Agents*>(raw);
        hsa_device_type_t kind{};
        auto rc = hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &kind);
        if (rc != HSA_STATUS_SUCCESS) return rc;
        if (kind == HSA_DEVICE_TYPE_CPU && !a.cpu.handle) a.cpu = agent;
        if (kind == HSA_DEVICE_TYPE_GPU) {
            char arch[64]{};
            rc = hsa_agent_get_info(agent, HSA_AGENT_INFO_NAME, arch);
            if (rc != HSA_STATUS_SUCCESS) return rc;
            if (std::strcmp(arch, "gfx1201") && std::strcmp(arch, "gfx1151"))
                return HSA_STATUS_SUCCESS;
            const char* target = std::getenv("UKA_GLIMMER_NATIVE_ARCH");
            if (target && std::strcmp(arch, target)) return HSA_STATUS_SUCCESS;
            if (!a.gpu.handle || !std::strcmp(arch, "gfx1201")) {
                a.gpu = agent;
                std::memcpy(a.name, arch, sizeof arch);
            }
        }
        return HSA_STATUS_SUCCESS;
    }
};
struct Pools {
    hsa_amd_memory_pool_t args{}, device{};
    size_t total = 0;
    bool host = true;
    static hsa_status_t visit(hsa_amd_memory_pool_t pool, void* raw) {
        auto& p = *static_cast<Pools*>(raw);
        hsa_amd_segment_t kind{};
        uint32_t flags = 0;
        bool allowed = false;
        size_t bytes = 0;
        auto rc = hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &kind);
        if (rc != HSA_STATUS_SUCCESS || kind != HSA_AMD_SEGMENT_GLOBAL) return rc;
        rc = hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED,
                                          &allowed);
        if (rc != HSA_STATUS_SUCCESS || !allowed) return rc;
        rc = hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
        if (rc != HSA_STATUS_SUCCESS) return rc;
        rc = hsa_amd_memory_pool_get_info(pool, HSA_AMD_MEMORY_POOL_INFO_SIZE, &bytes);
        if (rc != HSA_STATUS_SUCCESS) return rc;
        if (p.host && (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT)) p.args = pool;
        if (!p.host && (flags & HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED) && bytes > p.total) {
            p.device = pool;
            p.total = bytes;
        }
        return HSA_STATUS_SUCCESS;
    }
};

struct Runtime {
    // This runner only accepts audited wave32 kernels with no private
    // segment and a kernarg block that fits one aligned ring slot.
    static constexpr size_t stride = 1024, bounce_bytes = 32 << 20;
    Agents agents;
    Pools pools;
    hsa_queue_t* queue = nullptr;
    hsa_signal_t done{};
    uint64_t hz = 0;
    std::byte* kernarg = nullptr;
    std::byte* bounce = nullptr;
    std::unordered_map<Bundle*, std::unique_ptr<Executable>> programs;
    std::unordered_map<const void*, Kernel> kernels;
    std::map<uintptr_t, size_t> allocations;
    std::unordered_map<hipGraph_t, std::unique_ptr<Graph>> graphs;
    std::unordered_map<hipGraphExec_t, std::unique_ptr<Graph>> execs;
    std::unique_ptr<Graph> capture;
    hipStream_t owner = nullptr;
    std::vector<Command> pending;
    uint64_t submits = 0, dispatches = 0, replays = 0;
    std::byte* host(size_t size) {
        void* ptr = nullptr;
        HS(hsa_amd_memory_pool_allocate(pools.args, size, 0, &ptr));
        auto rc = hsa_amd_agents_allow_access(1, &agents.gpu, nullptr, ptr);
        if (rc != HSA_STATUS_SUCCESS) {
            hsa_amd_memory_pool_free(ptr);
            hsa_checked(rc, "HSA host access");
        }
        return static_cast<std::byte*>(ptr);
    }
    std::unordered_map<hipStream_t, std::unique_ptr<char>> streams;

    Runtime() { HS(hsa_init()); }
    void initialize() {
        HS(hsa_iterate_agents(&Agents::visit, &agents));
        check(agents.cpu.handle && agents.gpu.handle, "no selected HSA agent");
        HS(hsa_amd_agent_iterate_memory_pools(agents.cpu, &Pools::visit, &pools));
        pools.host = false;
        HS(hsa_amd_agent_iterate_memory_pools(agents.gpu, &Pools::visit, &pools));
        check(pools.args.handle && pools.device.handle, "HSA memory pools");
        uint32_t cap = 0;
        HS(hsa_agent_get_info(agents.gpu, HSA_AGENT_INFO_QUEUE_MAX_SIZE, &cap));
        check(cap >= 4096, "HSA queue too small");
        HS(hsa_queue_create(
            agents.gpu, 4096, HSA_QUEUE_TYPE_SINGLE,
            [](hsa_status_t err, hsa_queue_t*, void*) {
                const char* msg = nullptr;
                hsa_status_string(err, &msg);
                fatal(msg ? msg : "queue error");
            },
            nullptr, 0, 0, &queue));
        HS(hsa_signal_create(1, 0, nullptr, &done));
        HS(hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &hz));
        check(hz > 0, "HSA clock");
        kernarg = host(stride * queue->size);
        bounce = host(bounce_bytes);
        check(reinterpret_cast<uintptr_t>(kernarg) % stride == 0, "kernarg alignment");
        pending.reserve(queue->size / 2);
        std::fprintf(stderr, "[aql] %s single queue %u\n", agents.name, queue->size);
    }
    ~Runtime() {
        if (std::getenv("UKA_NATIVE_PERF"))
            std::fprintf(stderr, "[aql] submissions=%llu kernels=%llu replays=%llu\n",
                         (unsigned long long)submits, (unsigned long long)dispatches,
                         (unsigned long long)replays);
        if (queue) hsa_queue_destroy(queue);
        if (done.handle) hsa_signal_destroy(done);
        programs.clear();
        for (auto [ptr, sz] : allocations) {
            (void)sz;
            hsa_amd_memory_pool_free(reinterpret_cast<void*>(ptr));
        }
        if (bounce) hsa_amd_memory_pool_free(bounce);
        if (kernarg) hsa_amd_memory_pool_free(kernarg);
        hsa_shut_down();
    }
    const Kernel& kernel(const void* fn) {
        auto cached = kernels.find(fn);
        if (cached != kernels.end()) return cached->second;
        for (auto& [key, b] : bundles()) {
            (void)key;
            auto entry = b->names.find(fn);
            if (entry == b->names.end()) continue;
            auto& prog = programs[b.get()];
            if (!prog) {
                auto p = std::make_unique<Executable>();
                p->load(b->data, agents.gpu, agents.name);
                prog = std::move(p);
            }
            const auto& name = entry->second;
            auto image = prog->parsed->load(name);
            hsa_executable_symbol_t symbol{};
            HS(hsa_executable_get_symbol_by_name(prog->exec, (name + ".kd").c_str(), &agents.gpu,
                                                 &symbol));
            uint64_t object = 0;
            uint32_t size = 0, lds = 0, priv = 0;
            HS(hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT,
                                              &object));
            HS(hsa_executable_symbol_get_info(
                symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &size));
            HS(hsa_executable_symbol_get_info(
                symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &lds));
            HS(hsa_executable_symbol_get_info(
                symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &priv));
            check(object && !priv && lds == image.lds_bytes && size == image.kernarg_size &&
                      size <= stride && image.kernarg_alignment <= stride,
                  "HSA kernel layout");
            return kernels.emplace(fn, Kernel{std::move(image), object, lds}).first->second;
        }
        throw std::runtime_error("unregistered HSA kernel");
    }
    void wait() {
        auto until = Clock::now() + std::chrono::seconds(30);
        do {
            auto value = hsa_signal_wait_scacquire(done, HSA_SIGNAL_CONDITION_LT, 1, hz / 100,
                                                   HSA_WAIT_STATE_ACTIVE);
            if (value == 0) return;
            if (value < 0) fatal("completion failure");
        } while (Clock::now() < until);
        fatal("completion timed out");
    }
    // Publish at most half a ring before waiting for the last dispatch.
    // Its barrier bit orders the preceding work and its completion signal
    // retires the whole batch, including the associated kernarg slots.
    void publish(std::span<const Command> list, int completions = 1) {
        if (list.empty()) return;
        check(completions == 1 || (completions == 2 && list.size() == 1), "completion count");
        if (list.size() > queue->size / 2) {
            auto n = queue->size / 2;
            while (list.size() > n) {
                publish(list.first(n));
                list = list.subspan(n);
            }
            publish(list);
            return;
        }
        hsa_signal_store_screlease(done, completions);
        // Some ROCr agents return a MULTI queue even if we requested
        // SINGLE. Use the reservation primitive for the actual type.
        const bool single = queue->type == HSA_QUEUE_TYPE_SINGLE;
        const auto begin = single ? hsa_queue_load_write_index_relaxed(queue)
                                  : hsa_queue_add_write_index_relaxed(queue, list.size());
        if (single) hsa_queue_store_write_index_relaxed(queue, begin + list.size());
        const auto end = begin + list.size();
        auto until = Clock::now() + std::chrono::seconds(30);
        while (end - hsa_queue_load_read_index_scacquire(queue) > queue->size)
            if (Clock::now() > until) fatal("AQL ring exhausted");
        auto* ring = static_cast<hsa_kernel_dispatch_packet_t*>(queue->base_address);
        static_assert(sizeof(*ring) == 64);
        for (size_t j = 0; j < list.size(); ++j) {
            const auto& item = list[j];
            const auto index = (begin + j) % queue->size;
            auto* slot = ring + index;
            auto pkt = item.packet;
            pkt.kernarg_address = kernarg + index * stride;
            std::memcpy(pkt.kernarg_address, item.args.data(), item.args.size());
            if (j + 1 == list.size()) pkt.completion_signal = done;
            // Packet remains invalid until the release of its header.
            std::memcpy(reinterpret_cast<char*>(slot) + 4, reinterpret_cast<const char*>(&pkt) + 4,
                        60);
            // System visibility at both host boundaries. Intermediate
            // kernels only consume data from this single GPU agent.
            const auto acquire = !j ? HSA_FENCE_SCOPE_SYSTEM : HSA_FENCE_SCOPE_AGENT;
            const auto release = j + 1 == list.size() ? HSA_FENCE_SCOPE_SYSTEM : HSA_FENCE_SCOPE_AGENT;
            uint32_t header = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
                              (1u << HSA_PACKET_HEADER_BARRIER) |
                              (acquire << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
                              (release << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE) |
                              (uint32_t(pkt.setup) << 16);
            __atomic_store_n(reinterpret_cast<uint32_t*>(slot), header, __ATOMIC_RELEASE);
        }
        hsa_signal_store_screlease(queue->doorbell_signal, end - 1);
        ++submits;
        dispatches += list.size();
        wait();
    }
    void flush() {
        check(!launch_failed, "previous kernel launch failed");
        check(!capture, "sync inside graph");
        publish(pending);
        pending.clear();
    }
    void emit(const void* fn, dim3 g, dim3 t, void** args, size_t extra, hipStream_t stream) {
        const auto& k = kernel(fn);
        check(g.x && g.y && g.z && t.x && t.y && t.z && t.x <= 1024 && t.y <= 1024 && t.z <= 1024 &&
                  t.x * t.y * t.z <= k.image.max_workgroup && g.x <= UINT32_MAX / t.x &&
                  g.y <= UINT32_MAX / t.y && g.z <= UINT32_MAX / t.z && extra <= 65536 &&
                  extra + k.lds <= 65536,
              "bad launch dimensions");
        Command cmd;
        auto& packet = cmd.packet;
        packet.setup = 3 << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
        packet.kernel_object = k.object;
        packet.workgroup_size_x = t.x;
        packet.workgroup_size_y = t.y;
        packet.workgroup_size_z = t.z;
        packet.grid_size_x = g.x * t.x;
        packet.grid_size_y = g.y * t.y;
        packet.grid_size_z = g.z * t.z;
        packet.group_segment_size = k.lds + extra;
        cmd.args = pack_kernel_arguments(k.image, args, {g.x, g.y, g.z}, {t.x, t.y, t.z}, extra);
        if (capture) {
            check(owner == stream, "cross stream graph");
            capture->items.emplace_back(std::move(cmd));
        } else {
            pending.emplace_back(std::move(cmd));
            if (pending.size() >= queue->size / 2) flush();
        }
    }
    bool range(const void* ptr, size_t bytes) {
        const auto addr = reinterpret_cast<uintptr_t>(ptr);
        auto it = allocations.upper_bound(addr);
        if (it == allocations.begin()) return false;
        --it;
        return bytes <= it->second && addr - it->first <= it->second - bytes;
    }
    // Staging copies complete before returning. This is also required for
    // the stack-allocated token and position inputs of a captured decode.
    void copy(void* dst, const void* src, size_t bytes, hipMemcpyKind kind, hipStream_t stream) {
        if (!bytes) return;
        check(src && dst, "null copy");
        if (kind == hipMemcpyDeviceToDevice) {
            check(range(dst, bytes) && range(src, bytes), "invalid d2d");
            void* argv[] = {&dst, &src, &bytes};
            emit(reinterpret_cast<const void*>(&uka_native_memcpy_kernel),
                 dim3(std::min<size_t>(8192, (bytes + 255) / 256)), dim3(256), argv, 0, stream);
            return;
        }
        flush();
        bool upload = kind == hipMemcpyHostToDevice;
        check((upload || kind == hipMemcpyDeviceToHost) && range(upload ? dst : src, bytes),
              "invalid host copy");
        auto* d = static_cast<std::byte*>(dst);
        auto* s = static_cast<const std::byte*>(src);
        for (size_t off = 0; off < bytes; off += bounce_bytes) {
            size_t n = std::min(bounce_bytes, bytes - off);
            if (upload) std::memcpy(bounce, s + off, n);
            hsa_signal_store_screlease(done, 1);
            HS(hsa_amd_memory_async_copy(upload ? d + off : bounce, upload ? agents.gpu : agents.cpu,
                                         upload ? bounce : s + off, upload ? agents.cpu : agents.gpu,
                                         n, 0, nullptr, done));
            wait();
            if (!upload) std::memcpy(d + off, bounce, n);
        }
    }
    void fill(void* dst, int value, size_t bytes, hipStream_t stream) {
        if (!bytes) return;
        check(range(dst, bytes), "invalid memset");
        uint32_t word = uint8_t(value) * 0x01010101u;
        const size_t aligned = bytes / 16 * 16;
        if (aligned) {
            check(!(reinterpret_cast<uintptr_t>(dst) % 16), "unaligned memset");
            void* argv[] = {&dst, &word, &bytes};
            emit(reinterpret_cast<const void*>(&uka_native_memset_kernel),
                 dim3(std::min<size_t>(8192, (bytes + 4095) / 4096)), dim3(256), argv, 0, stream);
        }
        if (bytes > aligned) {
            uint8_t rest[16];
            std::memset(rest, value, 16);
            copy(static_cast<std::byte*>(dst) + aligned, rest, bytes - aligned, hipMemcpyHostToDevice,
                 stream);
        }
    }
};
Runtime& state() {
    static auto runtime = [] {
        auto r = std::make_unique<Runtime>();
        r->initialize();
        return r;
    }();
    return *runtime;
}
} // namespace

extern "C" {
void** __hipRegisterFatBinary(const void* data) {
    struct Wrapper {
        uint32_t magic, version;
        const void *binary, *unused;
    };
    const auto* wrapper = static_cast<const Wrapper*>(data);
    if (!wrapper || wrapper->magic != 0x48495046 || wrapper->version != 1 || !wrapper->binary)
        fatal("bundle");
    auto b = std::make_unique<Bundle>();
    b->data = wrapper->binary;
    void** key = reinterpret_cast<void**>(b.get());
    bundles().emplace(key, std::move(b));
    return key;
}
void __hipRegisterFunction(void** key, const void* fn, char*, const char* name, unsigned,
                           uint3* int3_unused, uint3*, dim3*, dim3*, int*) {
    (void)int3_unused;
    bundles().at(key)->names[fn] = name;
}
void __hipUnregisterFatBinary(void**) {}
hipError_t __hipPushCallConfiguration(dim3 grid, dim3 block, size_t shared, hipStream_t stream) {
    tls_config_grid = grid;
    tls_config_block = block;
    tls_config_shared = shared;
    tls_config_stream = stream;
    return hipSuccess;
}

hipError_t __hipPopCallConfiguration(dim3* grid, dim3* block, size_t* shared, hipStream_t* stream) {
    if (!grid || !block || !shared || !stream) return hipErrorInvalidValue;
    *grid = tls_config_grid;
    *block = tls_config_block;
    *shared = tls_config_shared;
    *stream = tls_config_stream;
    return hipSuccess;
}

hipError_t hipLaunchKernel(const void* fn, dim3 g, dim3 t, void** args, size_t shared,
                           hipStream_t stream) {
    const auto rc = guarded([&] { state().emit(fn, g, t, args, shared, stream); });
    if (rc != hipSuccess) launch_failed = true;
    return rc;
}
hipError_t hipGetLastError() {
    auto rc = last_error;
    last_error = hipSuccess;
    launch_failed = false;
    return rc;
}
const char* hipGetErrorString(hipError_t rc) { return rc == hipSuccess ? "success" : error_text; }
hipError_t hipGetDeviceCount(int* count) {
    return guarded([&] {
        (void)state();
        *count = 1;
    });
}
hipError_t hipGetDevice(int* device) {
    *device = 0;
    return hipSuccess;
}
hipError_t hipSetDevice(int device) {
    return guarded([&] {
        check(!device, "one AQL device");
        (void)state();
    });
}
hipError_t hipGetDevicePropertiesR0600(hipDeviceProp_tR0600* prop, int device) {
    return guarded([&] {
        check(!device, "AQL ordinal");
        auto& s = state();
        *prop = {};
        std::snprintf(prop->name, sizeof prop->name, "Glimmer ROCr AQL (%s)", s.agents.name);
        std::snprintf(prop->gcnArchName, sizeof prop->gcnArchName, "%s", s.agents.name);
        prop->warpSize = 32;
        prop->totalGlobalMem = s.pools.total;
        prop->maxThreadsPerBlock = 1024;
        prop->sharedMemPerBlock = 65536;
        uint32_t count = 0;
        HS(hsa_agent_get_info(s.agents.gpu,
                              static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_COMPUTE_UNIT_COUNT),
                              &count));
        prop->multiProcessorCount = count;
    });
}
hipError_t hipMemGetInfo(size_t* free, size_t* total) {
    return guarded([&] {
        auto& s = state();
        *total = s.pools.total;
        HS(hsa_agent_get_info(s.agents.gpu,
                              static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_MEMORY_AVAIL), free));
        *free = std::min(*free, *total);
    });
}
hipError_t hipMalloc(void** ptr, size_t bytes) {
    *ptr = nullptr;
    return guarded([&] {
        if (!bytes) return;
        auto& s = state();
        HS(hsa_amd_memory_pool_allocate(s.pools.device, bytes, 0, ptr));
        s.allocations.emplace(reinterpret_cast<uintptr_t>(*ptr), bytes);
    });
}
hipError_t hipFree(void* ptr) {
    if (!ptr) return hipSuccess;
    return guarded([&] {
        auto& s = state();
        s.flush();
        check(s.allocations.erase(reinterpret_cast<uintptr_t>(ptr)) == 1, "invalid free");
        HS(hsa_amd_memory_pool_free(ptr));
    });
}
hipError_t hipDeviceSynchronize() {
    return guarded([] { state().flush(); });
}
hipError_t hipStreamSynchronize(hipStream_t) { return hipDeviceSynchronize(); }
hipError_t hipStreamCreateWithFlags(hipStream_t* stream, unsigned int) {
    return guarded([&] {
        auto token = std::make_unique<char>();
        auto id = reinterpret_cast<hipStream_t>(token.get());
        state().streams.emplace(id, std::move(token));
        *stream = id;
    });
}
hipError_t hipStreamDestroy(hipStream_t stream) {
    return guarded([&] {
        auto& s = state();
        s.flush();
        check(s.streams.erase(stream) == 1, "invalid stream");
    });
}
hipError_t hipMemcpyAsync(void* dst, const void* src, size_t bytes, hipMemcpyKind kind,
                          hipStream_t stream) {
    return guarded([&] { state().copy(dst, src, bytes, kind, stream); });
}
hipError_t hipMemcpy(void* dst, const void* src, size_t bytes, hipMemcpyKind kind) {
    return guarded([&] {
        state().copy(dst, src, bytes, kind, nullptr);
        state().flush();
    });
}
hipError_t hipMemsetAsync(void* dst, int v, size_t bytes, hipStream_t stream) {
    return guarded([&] { state().fill(dst, v, bytes, stream); });
}
hipError_t hipMemset(void* dst, int v, size_t bytes) {
    return guarded([&] {
        state().fill(dst, v, bytes, nullptr);
        state().flush();
    });
}
hipError_t hipMemcpy2DAsync(void* dst, size_t dp, const void* src, size_t sp, size_t width,
                            size_t height, hipMemcpyKind kind, hipStream_t stream) {
    return guarded([&] {
        if (!width || !height) return;
        auto& s = state();
        check(kind == hipMemcpyDeviceToDevice && !(width % 16) && dp >= width && sp >= width &&
                  !(reinterpret_cast<uintptr_t>(dst) % 16) &&
                  !(reinterpret_cast<uintptr_t>(src) % 16) && dp % 16 == 0 && sp % 16 == 0 &&
                  (height - 1) <= (SIZE_MAX - width) / std::max(dp, sp) &&
                  s.range(dst, (height - 1) * dp + width) && s.range(src, (height - 1) * sp + width),
              "AQL 2D");
        void* args[] = {&dst, &src, &width, &height, &dp, &sp};
        s.emit(reinterpret_cast<const void*>(&uka_native_memcpy_2d_kernel),
               dim3((width + 4095) / 4096, height), dim3(256), args, 0, stream);
    });
}
hipError_t hipStreamBeginCapture(hipStream_t stream, hipStreamCaptureMode) {
    return guarded([&] {
        auto& s = state();
        s.flush();
        check(!stream || stream == hipStreamPerThread || s.streams.contains(stream), "unknown stream");
        s.capture = std::make_unique<Graph>();
        s.owner = stream;
    });
}
hipError_t hipStreamEndCapture(hipStream_t stream, hipGraph_t* out) {
    return guarded([&] {
        auto& s = state();
        check(!launch_failed && s.capture && stream == s.owner, "invalid capture");
        *out = reinterpret_cast<hipGraph_t>(s.capture.get());
        s.graphs.emplace(*out, std::move(s.capture));
        s.owner = nullptr;
    });
}
hipError_t hipGraphInstantiate(hipGraphExec_t* out, hipGraph_t graph, hipGraphNode_t*, char*, size_t) {
    return guarded([&] {
        auto& s = state();
        auto exec = std::make_unique<Graph>(*s.graphs.at(graph));
        *out = reinterpret_cast<hipGraphExec_t>(exec.get());
        s.execs.emplace(*out, std::move(exec));
    });
}
hipError_t hipGraphLaunch(hipGraphExec_t exec, hipStream_t) {
    return guarded([&] {
        auto& s = state();
        s.flush();
        s.publish(s.execs.at(exec)->items);
        ++s.replays;
    });
}
hipError_t hipGraphDestroy(hipGraph_t graph) {
    return guarded([&] { check(state().graphs.erase(graph) == 1, "graph destroy"); });
}
hipError_t hipGraphExecDestroy(hipGraphExec_t exec) {
    return guarded([&] { check(state().execs.erase(exec) == 1, "exec destroy"); });
}
} // extern "C"

extern "C" void uka_publish_step(uka::glimmer::gpu::chain::Program*);
extern "C" void uka_step_done(uka::glimmer::gpu::chain::Program*);

extern "C" hipError_t uka_glimmer_submit_steps(hipGraphExec_t* graphs, uka::glimmer::gpu::spec::Route* route,
                                uint32_t rounds, uint32_t* executed) {
    using namespace uka::glimmer::gpu;
    using namespace uka::glimmer::gpu::chain;
    return guarded([&] {
        auto& s = state();
        s.flush();
        check(rounds && rounds <= 256 && graphs && executed && s.range(route, sizeof(*route)),
              "invalid GPU replay");
        check(std::string_view(s.agents.name) == "gfx1201", "AQL replay architecture");
        std::array<std::span<const Command>, spec::stop> programs;
        size_t entries = 1;
        for (int i = 0; i < spec::stop; ++i) {
            if (graphs[i]) {
                programs[i] = s.execs.at(graphs[i])->items;
                check(!programs[i].empty() && programs[i].size() < 2048, "graph size");
                entries += programs[i].size() + 1;
            }
        }
        check(entries > 1, "empty program");
        struct Resources {
            hsa_queue_t* queue{};
            std::byte* area{};
            ~Resources() {
                if (queue) hsa_queue_destroy(queue);
                if (area) hsa_amd_memory_pool_free(area);
            }
        } holder;
        hsa_queue_type32_t type = HSA_QUEUE_TYPE_SINGLE;
        HS(hsa_agent_get_info(s.agents.gpu, HSA_AGENT_INFO_QUEUE_TYPE, &type));
        check(type == HSA_QUEUE_TYPE_MULTI, "multiproducer queue required");
        HS(hsa_queue_create(s.agents.gpu, 4096, HSA_QUEUE_TYPE_MULTI,
            [](hsa_status_t err, hsa_queue_t*, void*) {
                const char* msg = nullptr;
                hsa_status_string(err, &msg);
                fatal(msg ? msg : "replay queue");
            }, nullptr, 0, 0, &holder.queue));
        check(holder.queue->type == HSA_QUEUE_TYPE_MULTI && holder.queue->size >= 4096 &&
              !(holder.queue->size & (holder.queue->size - 1)), "AQL step queue");
        constexpr size_t stride = Runtime::stride;
        using Packet = hsa_kernel_dispatch_packet_t;
        static_assert(sizeof(Packet) == 64 && sizeof(Program) <= stride);
        holder.area = s.host(stride + entries * (stride + sizeof(Packet)));
        check(reinterpret_cast<uintptr_t>(holder.area) % stride == 0, "program alignment");
        // No packet refers to the host queue's temporary kernarg ring.
        // Reserve an aligned, fixed slot for every captured command.
        auto* p = new (holder.area) Program{};
        p->queue = holder.queue;
        p->route = route;
        p->limit = p->remaining = rounds;
        auto* base = holder.area + stride;
        auto* packets = reinterpret_cast<Packet*>(base + entries * stride);
        void* args[] = {&p};
        auto command = [&](const void* fn, int threads) {
            s.emit(fn, dim3(1), dim3(threads), args, 0, nullptr);
            auto cmd = std::move(s.pending.back());
            s.pending.pop_back();
            return cmd;
        };
        Command step = command(reinterpret_cast<const void*>(&uka_publish_step), 256);
        Command finish = command(reinterpret_cast<const void*>(&uka_step_done), 1);
        size_t used = 0;
        auto append = [&](const Command& cmd, bool final, bool boundary) {
            check(cmd.args.size() <= stride && used < entries, "bad step args");
            auto* dst = new (packets + used) Packet(cmd.packet);
            dst->kernarg_address = base + stride * used++;
            std::memcpy(dst->kernarg_address, cmd.args.data(), cmd.args.size());
            if (final) dst->completion_signal = s.done;
            const unsigned fence = boundary ? HSA_FENCE_SCOPE_SYSTEM : HSA_FENCE_SCOPE_AGENT;
            dst->header = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
                          (1u << HSA_PACKET_HEADER_BARRIER) |
                          (fence << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
                          (fence << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
        };
        for (int i = 0; i < spec::stop; ++i) {
            const auto program = programs[i];
            if (program.empty()) continue;
            p->paths[i] = Path{packets + used, static_cast<uint32_t>(program.size() + 1)};
            for (size_t j = 0; j < program.size(); ++j) append(program[j], false, j == 0);
            append(step, false, true);
        }
        p->paths[spec::stop] = Path{packets + used, 1};
        append(finish, true, true);
        // The CPU submits a single bootstrap on the normal queue. All
        // subsequent packets are on the GPU-only queue. Both the bootstrap
        // and the terminating kernel must retire before freeing any args.
        check(used == entries, "incomplete AQL program");
        s.publish({&step, 1}, 2);
        check(p->finished == 1 && p->remaining <= rounds, "AQL completion count");
        *executed = rounds - p->remaining;
        s.replays += *executed;
        const auto writes = hsa_queue_load_write_index_scacquire(holder.queue);
        check(writes >= *executed * 2 + 1 && writes <= 2048ull * *executed + 1, "AQL count");
        s.dispatches += writes;
        std::fprintf(stderr, "[aql] GPU rounds=%u packets=%llu\n", *executed,
                     static_cast<unsigned long long>(writes));
    });
}
