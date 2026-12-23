#pragma once

#include "uka/engine.hpp"
#include "uka/env_flags.hpp"

#include "engine_hcp.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <unistd.h>

namespace uka::engine_detail {

hipError_t wait_verify_batch(hipStream_t stream, hipEvent_t event, bool offload_prefill);

// Capture and dispatch must agree for every layer. A host read cannot
// observe router output until the recorded kernels have actually run.
struct Exl3TreeRouting {
    bool grouped = !std::getenv("UKA_EXL3_MOE_PERTOKEN");
    bool device_groups = env_flag_default_on(std::getenv("UKA_EXL3_TREE_DEVICE_GROUP"));
    bool host_observer = false;
    bool helper = false;

    bool on_device(const LayerWeights& lw) const {
        return grouped && device_groups && !host_observer && lw.m1_experts && lw.m1_hot_slot &&
               (helper || !lw.m1_has_cold);
    }
};

// Signed dimensions for engine loops and kernel launch arguments.
struct ModelGeometry {
    explicit ModelGeometry(const Qwen4ExpConfig& config) : config(config) {}

    int hidden() const { return static_cast<int>(config.embedding_length); }
    int value_heads() const { return static_cast<int>(config.ssm_time_step_rank); }
    int key_heads() const { return static_cast<int>(config.ssm_group_count); }
    int attention_head_dim() const { return static_cast<int>(config.key_length); }
    int experts() const { return static_cast<int>(config.expert_count); }
    int experts_per_token() const { return static_cast<int>(config.expert_used_count); }
    int expert_hidden() const { return static_cast<int>(config.expert_ffn_length); }
    int hc_streams() const { return static_cast<int>(config.hc_count); }
    int hc_rank() const { return static_cast<int>(config.hc_low_rank); }
    int qsa_interval() const { return static_cast<int>(config.full_attention_interval); }
    int hc_width() const { return hidden() * hc_streams(); }
    bool is_ple_layer(uint32_t layer) const { return config.is_ple_layer(layer); }

private:
    const Qwen4ExpConfig& config;
};

inline float f16_to_f32_host(uint16_t h) {
    uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f = 0;
    if (exp == 0) {
        if (mant != 0) {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            f = sign | (exp << 23) | (mant << 13);
        } else {
            f = sign;
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

// UKA_ALLOC_FILL=<byte>: memset every allocation at alloc time (uninit-read probe).
// UKA_ALLOC_FILL255=<tag-substring>: sites whose tag contains it fill 255 instead.
// UKA_ALLOC_LOG=1: log each allocation's size + address mod 256.
inline int alloc_fill_byte() {
    static const int v = [] {
        const char* e = std::getenv("UKA_ALLOC_FILL");
        return e ? std::atoi(e) : -1;
    }();
    return v;
}
// Tagged fill: returns fill byte for this site (-1 = no fill).
inline int alloc_fill_byte_tag(const char* tag) {
    const int v = alloc_fill_byte();
    if (v < 0) return -1;
    if (const char* t = std::getenv("UKA_ALLOC_FILL255"); t && tag && std::strstr(tag, t))
        return 255;
    return v;
}
// Default-stream memset + device sync so the fill can never overlap the next
// launch on a non-blocking stream.
inline void alloc_fill_memset(void* p, size_t bytes, const char* tag) {
    const int v = alloc_fill_byte_tag(tag);
    if (v < 0) return;
    hipMemset(p, v, bytes);
    hipDeviceSynchronize();
}
inline bool alloc_log_enabled() {
    static const bool v = std::getenv("UKA_ALLOC_LOG") != nullptr;
    return v;
}
inline bool prof_enabled() {
    const char* v = std::getenv("UKA_PROF");
    return v && v[0] != '0';
}
inline bool state_dump_enabled() {
    static const bool v = std::getenv("UKA_STATE_DUMP") != nullptr;
    return v;
}
inline bool dump_layers_enabled() {
    static const bool v = std::getenv("UKA_DUMP_LAYERS") != nullptr;
    return v;
}
inline void state_dump_line(const char* what, int pos, int layer, const void* ptr, size_t bytes) {
    hipDeviceSynchronize();
    std::vector<uint8_t> tmp(bytes);
    if (hipMemcpy(tmp.data(), ptr, bytes, hipMemcpyDeviceToHost) != hipSuccess) return;
    uint64_t h = 1469598103934665603ULL;
    for (uint8_t b : tmp) { h ^= b; h *= 1099511628211ULL; }
    std::fprintf(stderr, "[sd] pos=%d %s%d=%016llx\n", pos, what, layer, (unsigned long long)h);
    std::fflush(stderr);
    static const char* raw_dir = std::getenv("UKA_STATE_RAW_DIR");
    if (raw_dir && ((what[0] == 'p' && what[1] == 'f' && what[2] == 'L') ||
                    std::strncmp(what, "pfLogits", 8) == 0)) {
        char path[512];
        std::snprintf(path, sizeof(path), "%s/%s%d_p%d.bin", raw_dir, what, layer, (int)getpid());
        FILE* f = std::fopen(path, "wb");
        if (f) { std::fwrite(tmp.data(), 1, tmp.size(), f); std::fclose(f); }
    }
}
inline void alloc_log(const void* p, size_t bytes, const char* tag) {
    if (alloc_log_enabled())
        std::fprintf(stderr, "[alloc] %s %zu bytes @%p mod256=%zu\n", tag, bytes, p,
                     reinterpret_cast<uintptr_t>(p) & 255);
}
template <typename T>
inline bool alloc_vram(T*& ptr, size_t count, std::vector<void*>& track, std::string& err) {
    void* p = nullptr;
    hipError_t st = hipMalloc(&p, count * sizeof(T));
    if (st != hipSuccess) {
        err = std::string("hipMalloc failed: ") + hipGetErrorString(st);
        return false;
    }
    alloc_fill_memset(p, count * sizeof(T), "vram");
    alloc_log(p, count * sizeof(T), "vram");
    ptr = static_cast<T*>(p);
    track.push_back(p);
    return true;
}

// Pre-upload an instantiated exec graph so the first hipGraphLaunch does not pay
// the device-upload cost. Non-fatal: a failed upload still leaves a valid exec.
inline void upload_graph_exec(hipGraphExec_t exec, hipStream_t ps) {
    if (!exec) return;
    const hipError_t st = hipGraphUpload(exec, ps);
    if (st != hipSuccess) {
        std::fprintf(stderr, "[uka] hipGraphUpload failed (non-fatal): %s\n", hipGetErrorString(st));
    }
}

inline bool exl3_status(hipError_t status, std::string& err) {
    if (status == hipSuccess) return true;
    err = std::string("EXL3: ") + hipGetErrorString(status);
    return false;
}
template <typename F>
inline void parallel_elems(size_t i0, size_t i1, F&& fn) {
    const int nt = std::min<int>(12, std::max<int>(1, static_cast<int>(std::thread::hardware_concurrency())));
    if (i1 - i0 < 65536 || nt <= 1) {
        for (size_t i = i0; i < i1; ++i) fn(i);
        return;
    }
    std::vector<std::thread> ws;
    ws.reserve(nt);
    for (int t = 0; t < nt; ++t) {
        const size_t a = i0 + (i1 - i0) * size_t(t) / nt;
        const size_t b = i0 + (i1 - i0) * size_t(t + 1) / nt;
        ws.emplace_back([&, a, b]() { for (size_t i = a; i < b; ++i) fn(i); });
    }
    for (auto& w : ws) w.join();
}
inline bool gdn_decode_fuse_io() {
    return env_flag_default_on(std::getenv("UKA_GDN_DECODE_FUSE_IO"));
}

inline hipError_t dbg_dump_r(const char* tag, int l, const char* phase, const float* R,
                       int n_rows, int hc_dim, hipStream_t ps) {
    if (!std::getenv("UKA_TREE_DEBUG")) return hipSuccess;
    std::vector<float> h(size_t(n_rows) * hc_dim);
    auto status = hipMemcpyAsync(h.data(), R, h.size() * sizeof(float), hipMemcpyDeviceToHost, ps);
    if (status == hipSuccess) status = hipStreamSynchronize(ps);
    if (status != hipSuccess) return status;
    std::fprintf(stderr, "[dbg-R] %s l=%02d %s |", tag, l, phase);
    for (int r = 0; r < n_rows; ++r) {
        double s = 0;
        for (int c = 0; c < hc_dim; ++c) s += std::fabs(h[size_t(r) * hc_dim + c]);
        std::fprintf(stderr, " %.3f", s);
    }
    std::fprintf(stderr, "\n");
    return hipSuccess;
}

} // namespace uka::engine_detail
