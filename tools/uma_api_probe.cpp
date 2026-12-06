// Synthetic probe for the GGUF+UMA post-registration stall.
// Replays the exact HIP call sequence uka runs between
// "[uka] 8060S UMA zero-copy expert registration succeeded" and "Model ready":
//   hipHostRegister(shard chunks) -> scratch hipMallocs -> helper hipMalloc ->
//   hipHostMalloc(mapped|coherent) -> hipHostGetDevicePointer x2 -> bigger pinned
//   alloc (prefill shared 288MiB) -> helper hipMalloc.
// Each step prints + flushes so a hang is attributable.
#include <hip/hip_runtime.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <mutex>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static void step(const char* what) {
    std::fprintf(stderr, "[probe %.1fs] %s\n", now_s(), what);
    std::fflush(stderr);
}
static bool ck(hipError_t st, const char* what) {
    if (st != hipSuccess) {
        std::fprintf(stderr, "[probe] FAIL %s: %s\n", what, hipGetErrorString(st));
        std::fflush(stderr);
        return false;
    }
    return true;
}

int main(int argc, char** argv) {
    const char* model_env = std::getenv("UKA_MODEL_DIR");
    const char* home_env = std::getenv("HOME");
    const std::string fallback_model = model_env && model_env[0]
        ? model_env
        : home_env && home_env[0]
              ? std::string(home_env) + "/models/UD-Q4_K_XL"
              : "models/UD-Q4_K_XL";
    const char* model_dir = argc > 1 ? argv[1] : fallback_model.c_str();
    const int pin_chunks = [] { const char* e = std::getenv("UKA_PIN_CHUNKS"); return e ? std::atoi(e) : 4; }();
    const int pin_pct = [] { const char* e = std::getenv("UKA_PROBE_PIN_PCT"); return e ? std::atoi(e) : 75; }();
    step("start");

    int count = 0;
    if (!ck(hipGetDeviceCount(&count), "hipGetDeviceCount")) return 1;
    std::fprintf(stderr, "[probe] %d devices\n", count);
    int helper = -1, primary = -1;
    for (int i = 0; i < count; ++i) {
        hipDeviceProp_t p{};
        hipGetDeviceProperties(&p, i);
        std::fprintf(stderr, "[probe] dev %d: %s %s integ=%d\n", i, p.name, p.gcnArchName, p.integrated);
        if (p.integrated) helper = i; else primary = i;
    }
    if (primary < 0) { std::fprintf(stderr, "no discrete gpu\n"); return 1; }
    if (!ck(hipSetDevice(primary), "hipSetDevice(primary)")) return 1;

    // Map shard files like gguf.cpp does.
    struct Shard { void* base; size_t size; };
    std::vector<Shard> shards;
    for (int i = 1; i <= 4; ++i) {
        char path[512];
        std::snprintf(path, sizeof(path), "%s/Qwen3.8-Flash-Next-UD-Q4_K_XL-0000%d-of-00004.gguf", model_dir, i);
        int fd = ::open(path, O_RDONLY);
        if (fd < 0) { std::fprintf(stderr, "open %s failed\n", path); return 1; }
        struct stat st{}; ::fstat(fd, &st);
        void* m = ::mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (m == MAP_FAILED) { std::fprintf(stderr, "mmap %s failed\n", path); return 1; }
        ::madvise(m, size_t(st.st_size), MADV_RANDOM);
        shards.push_back({m, size_t(st.st_size)});
    }
    step("mmap'd 4 shards");

    // Register ~75% of each shard (approximates the expert ranges) in
    // pin_chunks parallel threads per shard, mirroring launch_shard_uma_pin.
    std::vector<std::thread> threads;
    std::vector<void*> regs;
    std::mutex mu;
    const uint64_t kPage = 4096;
    for (size_t s = 0; s < shards.size(); ++s) {
        const size_t reg_len = shards[s].size * size_t(pin_pct) / 100;
        void* reg_ptr = shards[s].base;
        const size_t chunk_len = ((reg_len / pin_chunks) + kPage - 1) & ~(kPage - 1);
        const int nc = int((reg_len + chunk_len - 1) / chunk_len);
        for (int c = 0; c < nc; ++c) {
            const size_t off = size_t(c) * chunk_len;
            const size_t len = std::min(chunk_len, reg_len - off);
            void* ptr = static_cast<uint8_t*>(reg_ptr) + off;
            threads.emplace_back([&, s, ptr, len, helper] {
                madvise(ptr, len, MADV_WILLNEED);
                if (helper >= 0) hipSetDevice(helper);
                hipError_t st = hipHostRegister(ptr, len, hipHostRegisterMapped | hipHostRegisterReadOnly);
                if (st != hipSuccess) {
                    std::fprintf(stderr, "[probe] shard %zu register FAIL: %s\n", s, hipGetErrorString(st));
                    std::fflush(stderr);
                    return;
                }
                void* dev_p = nullptr;
                hipError_t gst = hipHostGetDevicePointer(&dev_p, ptr, 0);
                if (gst == hipSuccess && dev_p) {
                    std::lock_guard<std::mutex> lk(mu);
                    regs.push_back(ptr);
                    std::fprintf(stderr, "[probe] shard %zu chunk registered+mapped (%.1fs)\n", s, now_s());
                    std::fflush(stderr);
                } else {
                    std::fprintf(stderr, "[probe] shard %zu getdevptr FAIL: %s\n", s, hipGetErrorString(gst));
                    std::fflush(stderr);
                }
            });
        }
        std::fprintf(stderr, "[probe] shard %zu pin launched (%.2f GiB)\n", s, reg_len / 1073741824.0);
        std::fflush(stderr);
    }
    for (auto& t : threads) t.join();
    std::fprintf(stderr, "[probe] %zu regions registered (%.1fs)\n", regs.size(), now_s());
    std::fflush(stderr);

    // UKA_PROBE_FREE_UNPINNED=1: drop page-cache pages outside the registered
    // span (mirrors a hypothetical engine madvise that releases uploaded shard
    // bytes once nothing host-side needs them).
    if (std::getenv("UKA_PROBE_FREE_UNPINNED")) {
        step("madvise DONTNEED unpinned shard tails");
        for (size_t s = 0; s < shards.size(); ++s) {
            const size_t reg_len = shards[s].size * size_t(pin_pct) / 100;
            const size_t off = (reg_len + kPage - 1) & ~(kPage - 1);
            if (off < shards[s].size) {
                ::madvise(static_cast<uint8_t*>(shards[s].base) + off,
                          shards[s].size - off, MADV_DONTNEED);
            }
        }
        step("DONTNEED done");
    }

    hipSetDevice(primary);
    step("post-registration: scratch hipMalloc batch x48");
    std::vector<void*> allocs;
    for (int i = 0; i < 48; ++i) {
        void* p = nullptr;
        if (!ck(hipMalloc(&p, 4 * 1024 * 1024), "hipMalloc scratch")) return 1;
        allocs.push_back(p);
    }
    step("scratch allocs done");

    if (helper >= 0) {
        step("helper hipMalloc (h8060_inter)");
        hipSetDevice(helper);
        void* hp = nullptr;
        if (!ck(hipMalloc(&hp, 64 * 1024), "hipMalloc helper")) return 1;
        allocs.push_back(hp);
        hipSetDevice(primary);
        step("helper hipMalloc done");
    }

    step("hipHostMalloc shared (64KiB mapped|coherent)");
    void* shared = nullptr;
    if (!ck(hipHostMalloc(&shared, 64 * 1024, hipHostMallocMapped | hipHostMallocCoherent), "hipHostMalloc shared")) return 1;
    step("hipHostMalloc done");
    void* sd0 = nullptr;
    if (!ck(hipHostGetDevicePointer(&sd0, shared, 0), "getdevptr dev0")) return 1;
    if (helper >= 0) {
        hipSetDevice(helper);
        void* sd1 = nullptr;
        if (!ck(hipHostGetDevicePointer(&sd1, shared, 0), "getdevptr dev1")) return 1;
        hipSetDevice(primary);
    }
    step("device pointers resolved");

    step("hipMemset batch (reset_state analog)");
    for (void* p : allocs) if (p) ck(hipMemset(p, 0, 64 * 1024), "hipMemset");
    step("memsets done");

    step("hipHostMalloc prefill shared (288MiB)");
    void* pf = nullptr;
    if (!ck(hipHostMalloc(&pf, 288 * 1024 * 1024, hipHostMallocMapped | hipHostMallocCoherent), "hipHostMalloc prefill")) return 1;
    step("prefill shared alloc done");

    if (helper >= 0) {
        step("helper hipMalloc c_inter (~100MiB)");
        hipSetDevice(helper);
        void* ci = nullptr;
        if (!ck(hipMalloc(&ci, 100 * 1024 * 1024), "hipMalloc c_inter")) return 1;
        void* co = nullptr;
        if (!ck(hipMalloc(&co, 40 * 1024 * 1024), "hipMalloc c_out")) return 1;
        hipSetDevice(primary);
        step("helper prefill allocs done");
    }
    step("PROBE COMPLETE — no stall observed");
    return 0;
}
