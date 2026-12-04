#include "uka/engine.hpp"
#include "uka/env_flags.hpp"
#include "uka/dfly2_draft.hpp"
#include "uka/dfly2_export.hpp"
#include "uka/direct_reader.hpp"
#include "uka/hot_profile.hpp"
#include "uka/jp_suffix.hpp"
#include "uka/kernels.hpp"
#include "uka/lmhead_fused.hpp"
#include "uka/prefill_kernels.hpp"
#include "uka/qwen4_kernels.hpp"
#include "uka/quant.hpp"
#include "uka/spec_sampling.hpp"
#include "uka/sequoia_tree.hpp"
#include "uka/tree_evict_lut.hpp"
#include "uka/tree_evict_select.hpp"
#include "uka/tree_qsa_ple.hpp"
#include "uka/treewy_gdn.hpp"
#include "uka/zh_filter_tables.hpp"

#include <sys/mman.h>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <immintrin.h>
#include <mutex>
#include <new>
#include <numeric>
#include <thread>
#include <unistd.h>
#include <unordered_set>

namespace uka {

namespace {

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
int alloc_fill_byte() {
    static const int v = [] {
        const char* e = std::getenv("UKA_ALLOC_FILL");
        return e ? std::atoi(e) : -1;
    }();
    return v;
}
// Tagged fill: returns fill byte for this site (-1 = no fill).
int alloc_fill_byte_tag(const char* tag) {
    const int v = alloc_fill_byte();
    if (v < 0) return -1;
    if (const char* t = std::getenv("UKA_ALLOC_FILL255"); t && tag && std::strstr(tag, t))
        return 255;
    return v;
}
// Default-stream memset + device sync so the fill can never overlap the next
// launch on a non-blocking stream.
void alloc_fill_memset(void* p, size_t bytes, const char* tag) {
    const int v = alloc_fill_byte_tag(tag);
    if (v < 0) return;
    hipMemset(p, v, bytes);
    hipDeviceSynchronize();
}
bool alloc_log_enabled() {
    static const bool v = std::getenv("UKA_ALLOC_LOG") != nullptr;
    return v;
}
bool state_dump_enabled() {
    static const bool v = std::getenv("UKA_STATE_DUMP") != nullptr;
    return v;
}
bool dump_layers_enabled() {
    static const bool v = std::getenv("UKA_DUMP_LAYERS") != nullptr;
    return v;
}
void state_dump_line(const char* what, int pos, int layer, const void* ptr, size_t bytes) {
    hipDeviceSynchronize();
    std::vector<uint8_t> tmp(bytes);
    if (hipMemcpy(tmp.data(), ptr, bytes, hipMemcpyDeviceToHost) != hipSuccess) return;
    uint64_t h = 1469598103934665603ULL;
    for (uint8_t b : tmp) { h ^= b; h *= 1099511628211ULL; }
    std::fprintf(stderr, "[sd] pos=%d %s%d=%016llx\n", pos, what, layer, (unsigned long long)h);
    std::fflush(stderr);
    static const char* raw_dir = std::getenv("UKA_STATE_RAW_DIR");
    if (raw_dir && what[0] == 'p' && what[1] == 'f' && what[2] == 'L') {
        char path[512];
        std::snprintf(path, sizeof(path), "%s/%s%d_p%d.bin", raw_dir, what, layer, (int)getpid());
        FILE* f = std::fopen(path, "wb");
        if (f) { std::fwrite(tmp.data(), 1, tmp.size(), f); std::fclose(f); }
    }
}
void alloc_log(const void* p, size_t bytes, const char* tag) {
    if (alloc_log_enabled())
        std::fprintf(stderr, "[alloc] %s %zu bytes @%p mod256=%zu\n", tag, bytes, p,
                     reinterpret_cast<uintptr_t>(p) & 255);
}
template <typename T>
bool alloc_vram(T*& ptr, size_t count, std::vector<void*>& track, std::string& err) {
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
void upload_graph_exec(hipGraphExec_t exec, hipStream_t ps) {
    if (!exec) return;
    const hipError_t st = hipGraphUpload(exec, ps);
    if (st != hipSuccess) {
        std::fprintf(stderr, "[uka] hipGraphUpload failed (non-fatal): %s\n", hipGetErrorString(st));
    }
}

} // namespace

UkaEngine::~UkaEngine() {
    unload();
}

void UkaEngine::destroy_graphs() {
    if (rt_.primary().id >= 0) hipSetDevice(rt_.primary().id);
    destroy_m1_decode_graphs();
    if (m1_hot_graph_) {
        hipGraphExecDestroy(m1_hot_graph_);
        m1_hot_graph_ = nullptr;
    }
    for (auto& g : pre_graphs_) {
        if (g) hipGraphExecDestroy(g);
    }
    pre_graphs_.clear();
    for (auto& g : shared_graphs_) {
        if (g) hipGraphExecDestroy(g);
    }
    shared_graphs_.clear();
    for (auto& g : decode_layer_graphs_) {
        if (g) hipGraphExecDestroy(g);
    }
    decode_layer_graphs_.clear();
    if (lm_graph_) {
        hipGraphExecDestroy(lm_graph_);
        lm_graph_ = nullptr;
    }
    for (auto& g : pre_sparse_graphs_) {
        if (g) hipGraphExecDestroy(g);
    }
    pre_sparse_graphs_.clear();
    for (auto& g : pre_sparse_srcs_) {
        if (g) hipGraphDestroy(g);
    }
    pre_sparse_srcs_.clear();
    pre_sparse_nodes_.clear();
    if (ev_primary_) {
        hipEventDestroy(ev_primary_);
        ev_primary_ = nullptr;
    }
    if ((ev_helper_ || m1_cold_graph_) && rt_.has_helper()) {
        hipSetDevice(rt_.helper().id);
        if (m1_cold_graph_) {
            hipGraphExecDestroy(m1_cold_graph_);
            m1_cold_graph_ = nullptr;
        }
        if (ev_helper_) {
            hipEventDestroy(ev_helper_);
            ev_helper_ = nullptr;
        }
        hipSetDevice(rt_.primary().id);
    }
    graphs_ready_ = false;
}

void UkaEngine::load_hot_profile(const std::string& path) {
    profile_path_ = path;
    profile_sha256_.clear();
    const size_t n = size_t(model_.config().block_count) * model_.config().expert_count;
    expert_counts_.assign(n, 0);
    std::ifstream f(path, std::ios::binary);
    if (f) {
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)),
                                   std::istreambuf_iterator<char>());
        const size_t take = std::min(bytes.size(), n * sizeof(uint64_t));
        std::memcpy(expert_counts_.data(), bytes.data(), take);
        char hex[65];
        if (dfly2_sha256_hex(bytes.data(), bytes.size(), hex))
            profile_sha256_ = hex;
        std::fprintf(stderr,
                     "[uka] Loaded hot-expert frequency profile: path=%s sha256=%s\n",
                     path.c_str(), profile_sha256_.c_str());
    } else {
        std::fprintf(stderr,
                     "[uka] Hot-expert frequency profile missing: path=%s (zero counts)\n",
                     path.c_str());
    }
}

void UkaEngine::save_hot_profile() const {
    // Learned counts go to profile_save_path_ — NEVER the placement input
    // (profile_path_) unless a human explicitly named it via --save-profile.
    if (!save_profile_ || profile_save_path_.empty() || expert_counts_.empty()) return;
    std::ofstream f(profile_save_path_, std::ios::binary | std::ios::trunc);
    if (f) {
        f.write(reinterpret_cast<const char*>(expert_counts_.data()),
                static_cast<std::streamsize>(expert_counts_.size() * sizeof(uint64_t)));
    }
}

void UkaEngine::unload() {
    free_plain_batch();
    save_hot_profile();
    dfly2_ckpt_.reset();
    dfly2_exporter_.reset();
    dfly2_logit_slab_ = nullptr;  // device slab freed via vram_allocs_
    dfly2_f16_a_ = dfly2_f16_b_ = nullptr;
    if (exl3_prefetch_th_.joinable()) exl3_prefetch_th_.join();
    if (exl3_alloc_th_.joinable()) exl3_alloc_th_.join();
    if (exl3_alloc_host_) {
        hipHostFree(exl3_alloc_host_);
        exl3_alloc_host_ = nullptr;
        exl3_alloc_dev_ = nullptr;
        exl3_alloc_bytes_ = 0;
    }
    for (int b = 0; b < 2; ++b) {
        if (exl3_hstage_ev_[b]) {
            hipEventDestroy(exl3_hstage_ev_[b]);
            exl3_hstage_ev_[b] = nullptr;
        }
        exl3_hstage_[b] = nullptr; // buffer itself freed via exl3_pinned_
        exl3_hstage_used_[b] = false;
    }
    exl3_dir_.clear();
    exl3_shards_total_ = 0;
    exl3_advised_vmas_.clear();
    if (expert_trace_fp_) {
        std::fclose(expert_trace_fp_);
        expert_trace_fp_ = nullptr;
    }
    destroy_graphs();
    free_verify_scratch();
    free_prefill_scratch();
    mtp_.unload();
    if (tree_draft_stream_) {
        hipStreamDestroy(tree_draft_stream_);
        tree_draft_stream_ = nullptr;
    }
    dflash2_.unload();
    suffix_drafter_.reset();
    vision_.unload();
    if (h8060_inter_ && rt_.has_helper()) {
        hipSetDevice(rt_.helper().id);
        hipFree(h8060_inter_);
        h8060_inter_ = nullptr;
    }
    if (rt_.primary().id >= 0) {
        hipSetDevice(rt_.primary().id);
        if (repack_tmp_) {
            hipFree(repack_tmp_);
            repack_tmp_ = nullptr;
            repack_tmp_cap_ = 0;
        }
        dfly2_gpu_release(dfly2_gpu_);
        dfly2_gpu_ready_ = false;
        for (void* p : vram_allocs_) hipFree(p);
    }
    vram_allocs_.clear();
    for (void* p : uma_registered_) rt_.unregister_uma_region(p);
    uma_registered_.clear();
    for (void* p : uma_managed_) hipFree(p);
    uma_managed_.clear();
    cold_experts_fallback_.free();
    shared_.free();
    exl3_.reset();
    for (auto p : exl3_pinned_) hipHostFree(p);
    exl3_pinned_.clear();
    layers_.clear();
    gdn_state_.clear();
    gdn_conv_state_.clear();
    k_cache_.clear();
    v_cache_.clear();
    k_cache_q8_.clear();
    k_scale_q8_.clear();
    v_cache_q8_.clear();
    v_scale_q8_.clear();
    idx_k_cache_.clear();
    d_ban_mask_ = nullptr;
    h_ban_mask_.clear();
    ban_penalty_ = 0.0f;
    if (h_sample_logits_) {
        hipHostFree(h_sample_logits_);
        h_sample_logits_ = nullptr;
    }
    cached_tokens_.clear();
    hist_ops_.clear();
    d_tok_hist_ = nullptr;
    d_pen_logits_ = nullptr;
    d_hist_ops_ = nullptr;
    free(ple_table_ram_);
    ple_table_ram_ = nullptr;
    ple_table_host_ = nullptr;
    free(exl3_src_bounce_);
    exl3_src_bounce_ = nullptr;
    exl3_src_bounce_cap_ = 0;
    exl3_readers_.clear();
    exl3_direct_use_.clear();
    gguf_readers_.clear();
    gguf_direct_use_.clear();
    ckpt_store_.on_evict({});
    ckpt_store_.clear();
    ckpt_disk_.close();
    ckpt_disk_enabled_ = false;
    ckpt_dflash_file_.clear();
    if (ckpt_stage_) {
        hipHostFree(ckpt_stage_);
        ckpt_stage_ = nullptr;
    }
    model_.close();
    rt_.shutdown();
}

namespace {
bool exl3_status(hipError_t status, std::string& err) {
    if (status == hipSuccess) return true;
    err = std::string("EXL3: ") + hipGetErrorString(status);
    return false;
}

// Word-wise multiplicative hash — fast enough (~10 GB/s/thread) for the
// ~100 GB of loaded weights hashed under UKA_LOAD_HASH.
uint64_t hash_mix(const uint8_t* p, size_t n, uint64_t h) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        const __uint128_t m = __uint128_t(w + h) * 0x9e3779b97f4a7c15ULL;
        h ^= uint64_t(m) ^ uint64_t(m >> 64);
        h *= 0xbf58476d1ce4e5b9ULL;
    }
    for (; i < n; ++i) { h ^= p[i]; h *= 0xbf58476d1ce4e5b9ULL; }
    return h;
}

// UKA_LOAD_TIMING=1: per-phase wall-time marks on stderr ("[loadt] <phase> <sec>s [<MiB>]").
constexpr double kMiB = 1024.0 * 1024.0;
struct LoadPhaseTimer {
    const bool on = std::getenv("UKA_LOAD_TIMING") != nullptr;
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    void mark(const char* name, double mib = -1.0) {
        if (!on) return;
        const auto now = std::chrono::steady_clock::now();
        const double s = std::chrono::duration<double>(now - t0).count();
        t0 = now;
        if (mib >= 0.0) std::fprintf(stderr, "[loadt] %-15s %9.3f s  %10.1f MiB\n", name, s, mib);
        else            std::fprintf(stderr, "[loadt] %-15s %9.3f s\n", name, s);
        std::fflush(stderr);
    }
};

// Each payload starts on a vector-load boundary, independently of shard offsets.
size_t matrix_bytes(const Exl3Matrix& m) {
    return m.trellis_bytes + 2 * size_t(m.cols + m.rows);
}
void pack_matrix(Exl3Matrix& m, uint8_t*& host, uint8_t*& device,
                 const std::function<void(void*, const void*, size_t)>& cp) {
    auto copy = [&](const void*& data, size_t n) {
        cp(host, data, n);
        data = device;
        host += n;
        device += n;
    };
    copy(m.trellis, m.trellis_bytes);
    copy(m.suh, 2 * m.cols);
    copy(m.svh, 2 * m.rows);
}

// Split [i0, i1) elementwise work across a short-lived thread team.
template <typename F>
void parallel_elems(size_t i0, size_t i1, F&& fn) {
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
} // namespace

// Kernel readahead of every *.safetensors shard in the checkpoint directory (page-cache warm-up
// ahead of the lazy per-shard mmaps inside Exl3Checkpoint).
void UkaEngine::exl3_prefetch_files() {
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(exl3_dir_, ec)) {
        if (e.path().extension() != ".safetensors") continue;
        int fd = ::open(e.path().c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) continue;
        posix_fadvise(fd, 0, 0, POSIX_FADV_WILLNEED);
        ::close(fd);
    }
}

// MADV_WILLNEED on each mmap'd safetensors shard VMA (found via /proc/self/maps). Called once per
// layer; shards are mapped lazily on first tensor access, so this keeps discovering new VMAs until
// all of them have been advised.
void UkaEngine::exl3_advise_shards() {
    if (exl3_shards_total_ <= 0 || int(exl3_advised_vmas_.size()) >= exl3_shards_total_) return;
    std::ifstream maps("/proc/self/maps");
    std::string line;
    while (std::getline(maps, line)) {
        if (line.find(".safetensors") == std::string::npos ||
            line.find(exl3_dir_) == std::string::npos) continue;
        unsigned long long beg = 0, end = 0;
        if (std::sscanf(line.c_str(), "%llx-%llx", &beg, &end) != 2 || end <= beg) continue;
        if (!exl3_advised_vmas_.insert(static_cast<uintptr_t>(beg)).second) continue;
        madvise(reinterpret_cast<void*>(static_cast<uintptr_t>(beg)),
                static_cast<size_t>(end - beg), MADV_WILLNEED);
    }
}

void UkaEngine::init_exl3_direct_readers() {
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(exl3_dir_, ec)) {
        if (e.path().extension() != ".safetensors") continue;
        const std::string fn = e.path().filename().string();
        auto dr = std::make_unique<DirectReader>();
        // >=90% resident -> keep the buffered/mmap path for this file (warm
        // loads must not get slower); cold files get an O_DIRECT reader.
        const bool use = dr->open(e.path().string()) && dr->direct_ok() &&
                         file_resident_fraction(e.path().string()) < 0.9;
        exl3_readers_[fn] = std::move(dr);
        exl3_direct_use_[fn] = use;
    }
}

void UkaEngine::init_gguf_direct_readers() {
    const auto& shards = model_.shards();
    for (uint32_t i = 0; i < shards.size(); ++i) {
        auto dr = std::make_unique<DirectReader>();
        const bool use = dr->open(shards[i].path) && dr->direct_ok() &&
                         file_resident_fraction(shards[i].path) < 0.9;
        gguf_readers_[i] = std::move(dr);
        gguf_direct_use_[i] = use;
    }
}

const DirectReader* UkaEngine::gguf_reader(uint32_t shard_idx) const {
    auto it = gguf_direct_use_.find(shard_idx);
    if (it == gguf_direct_use_.end() || !it->second) return nullptr;
    return gguf_readers_.at(shard_idx).get();
}

const DirectReader* UkaEngine::src_reader(const void* src, uint64_t& off) const {
    if (!direct_load_) return nullptr;
    if (exl3_) {
        std::string path;
        if (!exl3_->locate(src, path, off)) return nullptr;
        const std::string fn = std::filesystem::path(path).filename().string();
        auto it = exl3_direct_use_.find(fn);
        if (it == exl3_direct_use_.end() || !it->second) return nullptr;
        return exl3_readers_.at(fn).get();
    }
    // GGUF shards: tensor pointers are mmap base + data_offset.
    const auto* p = static_cast<const uint8_t*>(src);
    const auto& shards = model_.shards();
    for (uint32_t i = 0; i < shards.size(); ++i) {
        const auto* base = static_cast<const uint8_t*>(shards[i].base);
        if (p >= base && p < base + shards[i].size) {
            const DirectReader* dr = gguf_reader(i);
            if (!dr) return nullptr;
            off = uint64_t(p - base);
            return dr;
        }
    }
    return nullptr;
}

bool UkaEngine::src_direct_copy(void* dst, const void* src, size_t n) {
    uint64_t off = 0;
    const DirectReader* dr = src_reader(src, off);
    return dr && dr->read_into(dst, off, n);
}

// Returns a readable pointer for a safetensors source range: the mmap pointer
// as-is (warm path) or the shared aligned bounce filled via O_DIRECT.
const uint8_t* UkaEngine::src_fetch(const void* src, size_t n) {
    uint64_t off = 0;
    const DirectReader* dr = src_reader(src, off);
    if (!dr) return static_cast<const uint8_t*>(src);
    if (n > exl3_src_bounce_cap_) {
        free(exl3_src_bounce_);
        exl3_src_bounce_ = nullptr;
        exl3_src_bounce_cap_ = 0;
        void* p = nullptr;
        if (posix_memalign(&p, 4096, n) != 0)
            return static_cast<const uint8_t*>(src);
        exl3_src_bounce_ = static_cast<uint8_t*>(p);
        exl3_src_bounce_cap_ = n;
    }
    if (!dr->read_into(exl3_src_bounce_, off, n))
        return static_cast<const uint8_t*>(src);
    return exl3_src_bounce_;
}

// UKA_LOAD_HASH=1: hash every recorded weight region (DtoH for device buffers)
// so mmap and direct loads can be compared bit-for-bit.
void UkaEngine::hash_loaded_weights() {
    const int nt = std::min<int>(8, std::max(1, int(std::thread::hardware_concurrency())));
    const size_t nr = load_hash_regions_.size();
    std::vector<uint64_t> h(nr, 0);
    std::atomic<size_t> next{0};
    std::vector<std::thread> ws;
    ws.reserve(nt);
    for (int t = 0; t < nt; ++t) ws.emplace_back([&, this] {
        std::vector<uint8_t> bounce(4u << 20);
        for (;;) {
            const size_t i = next.fetch_add(1);
            if (i >= nr) break;
            const auto& r = load_hash_regions_[i];
            if (!r.device) {
                h[i] = hash_mix(static_cast<const uint8_t*>(r.ptr), r.bytes, 0xcbf29ce484222325ULL);
                continue;
            }
            uint64_t v = 0xcbf29ce484222325ULL;
            hipSetDevice(rt_.primary().id);
            for (size_t done = 0; done < r.bytes; ) {
                const size_t n = std::min(bounce.size(), r.bytes - done);
                if (hipMemcpy(bounce.data(), static_cast<const uint8_t*>(r.ptr) + done, n,
                              hipMemcpyDeviceToHost) != hipSuccess) { v = 0; break; }
                v = hash_mix(bounce.data(), n, v);
                done += n;
            }
            h[i] = v;
        }
    });
    for (auto& w : ws) w.join();
    uint64_t digest = 0x9e3779b97f4a7c15ULL;
    size_t total = 0;
    for (size_t i = 0; i < nr; ++i) {
        total += load_hash_regions_[i].bytes;
        digest ^= hash_mix(reinterpret_cast<const uint8_t*>(&h[i]), 8, digest + i + load_hash_regions_[i].bytes);
    }
    std::fprintf(stderr, "[loadhash] regions=%zu bytes=%.2fGiB digest=%016llx\n",
                 nr, total / (1024.0 * 1024.0 * 1024.0), (unsigned long long)digest);
    std::fflush(stderr);
}

bool UkaEngine::ensure_exl3_hstage(std::string& err) {
    if (exl3_hstage_[0] && exl3_hstage_[1]) return true;
    constexpr size_t kChunk = size_t(64) << 20;
    for (int b = 0; b < 2; ++b) {
        if (exl3_hstage_[b] && exl3_hstage_ev_[b]) continue;
        hipError_t st = hipSuccess;
        if (!exl3_hstage_[b]) {
            void* p = nullptr;
            st = hipHostMalloc(&p, kChunk, hipHostMallocDefault);
            if (st == hipSuccess) {
                exl3_hstage_[b] = static_cast<uint8_t*>(p);
                exl3_pinned_.push_back(p);
            }
        }
        if (st == hipSuccess && !exl3_hstage_ev_[b])
            st = hipEventCreateWithFlags(&exl3_hstage_ev_[b], hipEventDisableTiming);
        if (st != hipSuccess) {
            err = "EXL3: pinned staging alloc failed";
            return false;
        }
        exl3_hstage_used_[b] = false;
    }
    return true;
}

// Ping-pong pinned staging -> async DMA pipeline on the transfer stream. fill(buf, off, n) writes
// the logical [off, off+n) byte range into buf (already drained of its previous DMA).
bool UkaEngine::exl3_stage_upload(uint8_t* dev, size_t total,
                                  const std::function<void(uint8_t*, size_t, size_t)>& fill,
                                  std::string& err) {
    if (!ensure_exl3_hstage(err)) return false;
    hipStream_t xfer = rt_.primary_xfer_stream();
    constexpr size_t kChunk = size_t(64) << 20;
    int b = 0;
    for (size_t off = 0; off < total; b ^= 1) {
        const size_t n = std::min(kChunk, total - off);
        if (exl3_hstage_used_[b]) {
            hipEventSynchronize(exl3_hstage_ev_[b]);
            exl3_hstage_used_[b] = false;
        }
        fill(exl3_hstage_[b], off, n);
        if (!exl3_status(hipMemcpyAsync(dev + off, exl3_hstage_[b], n, hipMemcpyHostToDevice, xfer), err) ||
            !exl3_status(hipEventRecord(exl3_hstage_ev_[b], xfer), err)) return false;
        exl3_hstage_used_[b] = true;
        off += n;
    }
    return true;
}

bool UkaEngine::upload_exl3_tensor(const std::string& name, DeviceTensor& dst, std::string& err) {
    std::string base = "model.language_model.";
    std::string key = name;
    if (name.starts_with("blk.")) {
        size_t end = name.find('.', 4);
        base += "layers." + name.substr(4, end - 4) + ".";
        key = name.substr(end + 1);
    }
    struct Mapping {
        const char* key;
        const char* path;
        std::vector<size_t> shape;
        bool quantized = false;
    };
    static const Mapping mappings[] = {
        {"token_embd.weight", "embed_tokens.weight", {248320, 2560}},
        {"output.weight", "lm_head", {248320, 2560}, true},
        {"output_hc_down.weight", "hyper_connection_mixer.input_mix_weight_down.weight", {320, 10240}},
        {"output_hc_up.weight", "hyper_connection_mixer.input_mix_weight_up.weight", {10240, 320}},
        {"output_hc_norm.weight", "hyper_connection_mixer.hc_norm.weight", {10240}},
        {"hc_attn_down.weight", "attn_hyper_connection.input_mix_weight_down.weight", {320, 10240}},
        {"hc_attn_up.weight", "attn_hyper_connection.input_mix_weight_up.weight", {10240, 320}},
        {"hc_attn_norm.weight", "attn_hyper_connection.hc_norm.weight", {10240}},
        {"hc_attn_inject.weight", "attn_hyper_connection.block_inject_weight.weight", {4, 10240}},
        {"hc_ffn_down.weight", "mlp_hyper_connection.input_mix_weight_down.weight", {320, 10240}},
        {"hc_ffn_up.weight", "mlp_hyper_connection.input_mix_weight_up.weight", {10240, 320}},
        {"hc_ffn_norm.weight", "mlp_hyper_connection.hc_norm.weight", {10240}},
        {"hc_ffn_inject.weight", "mlp_hyper_connection.block_inject_weight.weight", {4, 10240}},
        {"attn_qkv.weight", "linear_attn.in_proj_qkv", {10240, 2560}, true},
        {"attn_gate.weight", "linear_attn.in_proj_z", {6144, 2560}, true},
        {"ssm_out.weight", "linear_attn.out_proj", {2560, 6144}, true},
        {"ssm_alpha.weight", "linear_attn.in_proj_a.weight", {48, 2560}},
        {"ssm_beta.weight", "linear_attn.in_proj_b.weight", {48, 2560}},
        {"ssm_conv1d.weight", "linear_attn.conv1d.weight", {10240, 1, 4}},
        {"ssm_norm.weight", "linear_attn.norm.weight", {128}},
        {"ssm_dt.bias", "linear_attn.dt_bias", {48}},
        {"ssm_a", "linear_attn.A_log", {48}},
        {"attn_q.weight", "self_attn.q_proj", {12288, 2560}, true},
        {"attn_k.weight", "self_attn.k_proj", {512, 2560}, true},
        {"attn_v.weight", "self_attn.v_proj", {512, 2560}, true},
        {"attn_output.weight", "self_attn.o_proj", {2560, 6144}, true},
        {"attn_q_norm.weight", "self_attn.q_norm.weight", {256}},
        {"attn_k_norm.weight", "self_attn.k_norm.weight", {256}},
        {"indexer.q_proj.weight", "self_attn.indexer.index_qk_proj", {640, 2560}, true},
        {"indexer.q_norm.weight", "self_attn.indexer.q_layernorm.weight", {128}},
        {"indexer.k_norm.weight", "self_attn.indexer.k_layernorm.weight", {128}},
        {"ple_key.weight", "ple.key_proj.weight", {10240, 2560}},
        {"ple_value.weight", "ple.value_proj.weight", {2560, 2560}},
        {"ple_norm_key.weight", "ple.norm_key.weight", {10240}},
        {"ple_norm_conv.weight", "ple.norm_conv.weight", {10240}},
        {"ple_norm_query.weight", "ple.norm_query.weight", {10240}},
        {"ple_conv1d.weight", "ple.conv1d.weight", {10240, 1, 4}},
        {"ffn_gate_inp.weight", "mlp.gate.weight", {512, 2560}},
        {"ffn_gate_inp_shexp.weight", "mlp.shared_expert_gate.weight", {1, 2560}},
        {"ffn_down_shexp.weight", "mlp.shared_expert.down_proj", {2560, 640}, true},
        {"ffn_up_shexp.weight", "mlp.shared_expert.up_proj", {640, 2560}, true},
        {"ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj", {640, 2560}, true},
    };
    if (key == "indexer.k_proj.weight") return true; // Included in index_qk_proj.
    auto it = std::find_if(std::begin(mappings), std::end(mappings), [&](auto& m){return key == m.key;});
    if (it == std::end(mappings)) { err = "Unknown EXL3 tensor " + name; return false; }
    std::string path = key == "output.weight" ? it->path : base + it->path;
    auto allocate = [&](size_t bytes) {
        uint8_t* p;
        if (!alloc_vram(p, bytes, vram_allocs_, err)) return false;
        dst.ptr = p;
        dst.nbytes = bytes;
        return true;
    };
    hipStream_t xfer = rt_.primary_xfer_stream();
    if (it->quantized) {
        auto& m = dst.matrix;
        if (!exl3_->matrix(path, m, err)) return false;
        if (m.rows != int(it->shape[0]) || m.cols != int(it->shape[1]) || m.bits_x2() != 12) {
            err = "Unexpected projection dimensions or bitrate in " + path;
            return false;
        }
        if (!allocate(matrix_bytes(m))) return false;
        lt_io_bytes_ += matrix_bytes(m);
        uint8_t* device = static_cast<uint8_t*>(dst.ptr);
        for (auto field : {&m.trellis, &m.suh, &m.svh}) {
            size_t bytes = field == &m.trellis ? m.trellis_bytes : 2*(field == &m.suh ? m.cols : m.rows);
            const void* srcp = *field;
            if (direct_load_) {
                auto fill = [&](uint8_t* buf, size_t off, size_t n) {
                    const uint8_t* s = static_cast<const uint8_t*>(srcp) + off;
                    if (!src_direct_copy(buf, s, n)) std::memcpy(buf, s, n);
                };
                if (!exl3_stage_upload(device, bytes, fill, err)) return false;
            } else if (!exl3_status(hipMemcpyAsync(device, *field, bytes, hipMemcpyHostToDevice, xfer), err)) return false;
            *field = device;
            device += bytes;
        }
        if (load_hash_) load_hash_regions_.push_back({dst.ptr, matrix_bytes(m), true});
        return true;
    }
    const void* data;
    bool bf16;
    if (!exl3_->dense(path, it->shape, data, bf16, err)) return false;
    size_t count = std::accumulate(it->shape.begin(), it->shape.end(), size_t(1), std::multiplies<>());
    lt_io_bytes_ += count * 2;
    if (key == "token_embd.weight") {
        if (!bf16) { err = "Expected BF16 embeddings"; return false; }
        dst.type = TensorType::BF16;
        if (!allocate(count*2)) return false;
        if (load_hash_) load_hash_regions_.push_back({dst.ptr, count * 2, true});
        return exl3_status(hipMemcpyAsync(dst.ptr, data, count*2, hipMemcpyHostToDevice, xfer), err);
    }
    // Mixer and PLE projections originate from BF16 model parameters. Keep
    // these large matrices compact for the existing BF16 GEMV.
    bool compact = path.find("input_mix_weight") != std::string::npos ||
                   key == "ple_key.weight" || key == "ple_value.weight";
    bool add_one = key.find("norm") != std::string::npos && key != "ssm_norm.weight";
    const size_t esz = compact ? 2 : 4;
    const size_t out_bytes = count * esz;
    if (!allocate(out_bytes)) return false;
    dst.type = compact ? TensorType::BF16 : TensorType::F32;
    // Convert F16/BF16 -> F32 (or round-trip BF16 for compact tensors) in parallel,
    // pipelined through the ping-pong pinned staging buffers.
    auto fill = [&](uint8_t* buf, size_t off, size_t n) {
        const size_t i0 = off / esz, i1 = i0 + n / esz;
        // sdata[k*2] holds element (i0 + k): mmap pointer, or the aligned
        // bounce filled by O_DIRECT when UKA_DIRECT_LOAD is on.
        const uint8_t* sdata = static_cast<const uint8_t*>(data) + 2 * i0;
        if (direct_load_) sdata = src_fetch(sdata, (i1 - i0) * 2);
        if (compact) {
            uint16_t* halves = reinterpret_cast<uint16_t*>(buf);
            parallel_elems(i0, i1, [&](size_t i) {
                uint16_t bits;
                memcpy(&bits, sdata + 2*(i - i0), 2);
                float v = bf16 ? std::bit_cast<float>(uint32_t(bits)<<16) : f16_to_f32_host(bits);
                auto b = std::bit_cast<uint32_t>(v);
                halves[i - i0] = (b + 0x7fff + ((b >> 16) & 1)) >> 16;
            });
        } else {
            float* floats = reinterpret_cast<float*>(buf);
            parallel_elems(i0, i1, [&](size_t i) {
                uint16_t bits;
                memcpy(&bits, sdata + 2*(i - i0), 2);
                float v = bf16 ? std::bit_cast<float>(uint32_t(bits)<<16) : f16_to_f32_host(bits);
                floats[i - i0] = add_one ? 1.0f + v : key == "ssm_a" ? -std::exp(v) : v;
            });
        }
    };
    if (load_hash_) load_hash_regions_.push_back({dst.ptr, out_bytes, true});
    return exl3_stage_upload(static_cast<uint8_t*>(dst.ptr), out_bytes, fill, err);
}

bool UkaEngine::upload_exl3_experts(int layer, int hot, int next_hot, std::string& err) {
    auto& lw = layers_[layer];
    const int count = model_.config().expert_count;
    std::vector<int> order(count);
    std::iota(order.begin(), order.end(), 0);
    auto counts = expert_counts_.data() + layer*count;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b){return counts[a] > counts[b];});
    lw.hot_slot.assign(count, -1);
    for (int j = 0; j < hot; ++j) lw.hot_slot[order[j]] = j;
    lw.exl3_experts.resize(count);
    const std::string base = "model.language_model.layers." + std::to_string(layer) + ".mlp.experts.";
    if (!direct_load_) exl3_advise_shards(); // mmap readahead is wasted I/O under O_DIRECT reads

    // Gather every expert's matrix views + packed byte sizes (serial safetensors lookups).
    std::vector<size_t> expert_bytes(count, 0), off(count + 1, 0);
    for (int id = 0; id < count; ++id) {
        auto& expert = lw.exl3_experts[id];
        std::string prefix = base + std::to_string(id) + ".";
        for (auto [proj, m] : {std::pair{"gate_proj", &expert.gate}, {"up_proj", &expert.up}, {"down_proj", &expert.down}}) {
            if (!exl3_->matrix(prefix + proj, *m, err)) return false;
            bool down = m == &expert.down;
            if (m->rows != (down ? 2560 : 640) || m->cols != (down ? 640 : 2560) ||
                (m->bits_x2() != 4 && m->bits_x2() != 5) || m->cb != Exl3Codebook::MUL1) {
                err = "Unsupported expert " + prefix + proj;
                return false;
            }
            expert_bytes[id] += matrix_bytes(*m);
        }
    }
    for (int j = 0; j < count; ++j) off[j + 1] = off[j] + expert_bytes[order[j]];
    const size_t hot_bytes = off[hot];
    const size_t cold_bytes = off[count] - off[hot];
    lt_io_bytes_ += off[count];

    // Pack experts j0..j1 (rank order) into a contiguous host buffer while repointing
    // each matrix field at its final device address, split across a short-lived thread team.
    const int nt = std::min<int>(12, std::max(1, int(std::thread::hardware_concurrency())));
    const std::function<void(void*, const void*, size_t)> copy_fn =
        [this](void* d, const void* s, size_t n) {
            if (!src_direct_copy(d, s, n)) std::memcpy(d, s, n);
        };
    auto pack_range = [&](int j0, int j1, uint8_t* host_base, uint8_t* dev_base) {
        const int span = j1 - j0;
        const int use = std::min(nt, span);
        if (use <= 1) {
            for (int j = j0; j < j1; ++j) {
                uint8_t* hp = host_base + (off[j] - off[j0]);
                uint8_t* dp = dev_base + (off[j] - off[j0]);
                auto& e = lw.exl3_experts[order[j]];
                for (auto m : {&e.gate, &e.up, &e.down}) pack_matrix(*m, hp, dp, copy_fn);
            }
            return;
        }
        std::vector<std::thread> ws;
        ws.reserve(use);
        for (int t = 0; t < use; ++t) {
            const int a = j0 + span * t / use, b = j0 + span * (t + 1) / use;
            ws.emplace_back([&, a, b]() {
                for (int j = a; j < b; ++j) {
                    uint8_t* hp = host_base + (off[j] - off[j0]);
                    uint8_t* dp = dev_base + (off[j] - off[j0]);
                    auto& e = lw.exl3_experts[order[j]];
                    for (auto m : {&e.gate, &e.up, &e.down}) pack_matrix(*m, hp, dp, copy_fn);
                }
            });
        }
        for (auto& w : ws) w.join();
    };

    hipStream_t xfer = rt_.primary_xfer_stream();
    constexpr size_t kChunk = size_t(64) << 20;
    if (hot > 0) {
        if (!ensure_exl3_hstage(err)) return false;
        uint8_t* device = nullptr;
        if (!alloc_vram(device, hot_bytes, vram_allocs_, err)) return false;
        if (load_hash_) load_hash_regions_.push_back({device, hot_bytes, true});
        // Pack whole experts per <=64MB stage chunk, DMA'd on the xfer stream (ping-pong).
        int b = 0;
        for (int j = 0; j < hot; b ^= 1) {
            int j2 = j + 1;
            while (j2 < hot && off[j2 + 1] - off[j] <= kChunk) ++j2;
            if (exl3_hstage_used_[b]) {
                hipEventSynchronize(exl3_hstage_ev_[b]);
                exl3_hstage_used_[b] = false;
            }
            pack_range(j, j2, exl3_hstage_[b], device + off[j]);
            const size_t n = off[j2] - off[j];
            if (!exl3_status(hipMemcpyAsync(device + off[j], exl3_hstage_[b], n, hipMemcpyHostToDevice, xfer), err) ||
                !exl3_status(hipEventRecord(exl3_hstage_ev_[b], xfer), err)) return false;
            exl3_hstage_used_[b] = true;
            j = j2;
        }
    }
    if (hot < count) {
        // Adopt the next-layer mapped pinned buffer pre-allocated by the background thread
        // (or allocate synchronously on first layer / after an estimate miss).
        if (exl3_alloc_th_.joinable()) exl3_alloc_th_.join();
        void* host = nullptr;
        void* device = nullptr;
        if (exl3_alloc_host_ && exl3_alloc_bytes_ >= cold_bytes) {
            host = exl3_alloc_host_;
            device = exl3_alloc_dev_;
        } else if (exl3_alloc_host_) {
            hipHostFree(exl3_alloc_host_);
        }
        exl3_alloc_host_ = nullptr;
        exl3_alloc_dev_ = nullptr;
        exl3_alloc_bytes_ = 0;
        if (!host) {
            hipSetDevice(rt_.helper().id);
            void* pinned = nullptr;
            auto st = hipHostMalloc(&pinned, cold_bytes, hipHostMallocMapped);
            if (st == hipSuccess) st = hipHostGetDevicePointer(&device, pinned, 0);
            hipSetDevice(rt_.primary().id);
            if (!exl3_status(st, err)) return false;
            host = pinned;
        }
        exl3_pinned_.push_back(host);
        if (load_hash_) load_hash_regions_.push_back({host, cold_bytes, false});
        pack_range(hot, count, static_cast<uint8_t*>(host), static_cast<uint8_t*>(device));
        // Kick off next-layer pinned alloc in the background so it overlaps the upcoming
        // dense/hot uploads (bytes estimated by scaling this layer's cold payload).
        if (next_hot >= 0 && next_hot < count) {
            const size_t est = size_t(cold_bytes * (double(count - next_hot + 4) /
                                                    std::max(1, count - hot))) + (size_t(8) << 20);
            const int helper_id = rt_.helper().id;
            exl3_alloc_th_ = std::thread([this, est, helper_id]() {
                hipSetDevice(helper_id);
                void* p = nullptr;
                void* d = nullptr;
                if (hipHostMalloc(&p, est, hipHostMallocMapped) == hipSuccess &&
                    hipHostGetDevicePointer(&d, p, 0) == hipSuccess) {
                    exl3_alloc_host_ = p;
                    exl3_alloc_dev_ = d;
                    exl3_alloc_bytes_ = est;
                } else if (p) {
                    hipHostFree(p);
                }
            });
        }
    }
    lw.m1_has_cold = hot < count;
    return true;
}

void UkaEngine::project(const DeviceTensor& w, const float* x, float* y, int rows, int cols, hipStream_t stream) {
    if (exl3_ && w.matrix.valid()) {
        kernels::launch_f32_to_fp16(x, exl3_input_, cols, stream);
        auto input = reinterpret_cast<_Float16*>(exl3_input_);
        launch_exl3_gemv_f16(w.matrix, input, y, input, 1, stream);
    } else kernels::launch_gemv(w.type, w.ptr, x, y, rows, cols, stream);
}

bool UkaEngine::run_exl3_experts(int layer, std::string& err) {
    const auto& lw = layers_[layer];
    int hot = 0, cold = 0;
    for (unsigned i = 0; i < model_.config().expert_used_count; ++i) {
        int id = s_router_ids_[i];
        if (unsigned(id) >= lw.exl3_experts.size() || !std::isfinite(s_router_w_[i])) {
            err = "Invalid EXL3 router output at layer " + std::to_string(layer);
            return false;
        }
        ++expert_counts_[layer*lw.exl3_experts.size()+id];
        if (expert_aware_) expert_pending_.set(id);
        if (lw.hot_slot[id] >= 0) {
            exl3_hot_args_[hot] = lw.exl3_experts[id];
            s_hot_w_[hot++] = s_router_w_[i];
        } else {
            exl3_cold_args_[cold] = lw.exl3_experts[id];
            s_cold_w_[cold++] = s_router_w_[i];
        }
    }
    auto ps = rt_.primary_stream(), hs = rt_.helper_stream();
    int h = model_.config().embedding_length, f = model_.config().expert_ffn_length;
    if (cold) {
        hipSetDevice(rt_.helper().id);
        auto scratch = reinterpret_cast<_Float16*>(h8060_inter_);
        auto st = launch_exl3_moe_gate_up_swiglu(dev1_ptr(exl3_cold_args_), cold, f,
                      reinterpret_cast<_Float16*>(dev1_ptr(s_x_fp16_)), scratch, hs);
        if (st == hipSuccess) st = launch_exl3_moe_down_weighted(dev1_ptr(exl3_cold_args_), cold, h,
                      scratch, dev1_ptr(s_cold_w_), dev1_ptr(exl3_cold_out_), hs);
        if (st == hipSuccess) st = hipStreamWriteValue32(hs, dev1_ptr(s_sync_flag_), ++helper_sync_seq_, 0);
        hipSetDevice(rt_.primary().id);
        if (!exl3_status(st, err)) return false;
    }
    if (graphs_ready_) hipGraphLaunch(shared_graphs_[layer], ps);
    else record_layer_shared(layer, ps);
    if (hot) {
        auto scratch = reinterpret_cast<_Float16*>(d_hot_inter_);
        if (!exl3_status(launch_exl3_moe_gate_up_swiglu(dev0_ptr(exl3_hot_args_), hot, f,
                reinterpret_cast<_Float16*>(d_x_fp16_), scratch, ps), err) ||
            !exl3_status(launch_exl3_moe_down_weighted(dev0_ptr(exl3_hot_args_), hot, h,
                scratch, dev0_ptr(s_hot_w_), d_block_out_, ps), err)) return false;
        kernels::launch_f32_to_fp16(d_block_out_, d_hot_out_, h, ps);
    }
    if (cold) {
        if (!exl3_status(hipStreamWaitValue32(ps, dev0_ptr(s_sync_flag_), helper_sync_seq_, hipStreamWaitValueGte), err)) return false;
        kernels::launch_f32_to_fp16(dev0_ptr(exl3_cold_out_), dev0_ptr(s_cold_out_), h, ps);
    }
    kernels::launch_moe_combine_and_gr_write(d_sh_out_, d_hot_out_, dev0_ptr(s_cold_out_), hot, cold,
                                              d_inject_, d_R_, h, model_.config().hc_count, ps);
    return true;
}

hipError_t UkaEngine::record_exl3_m1_experts(bool cold) {
    const auto& cfg = model_.config();
    return launch_exl3_m1_experts(
        cold ? dev1_ptr(exl3_cold_args_) : d_m1_hot_,
        cold ? dev1_ptr(s_cold_w_) : d_m1_hot_w_,
        cold ? dev1_ptr(s_m1_cold_count_) : d_m1_hot_count_,
        cfg.expert_used_count, cfg.embedding_length, cfg.expert_ffn_length,
        reinterpret_cast<_Float16*>(cold ? dev1_ptr(s_x_fp16_) : d_x_fp16_),
        cold ? reinterpret_cast<_Float16*>(h8060_inter_) : reinterpret_cast<_Float16*>(d_hot_inter_),
        reinterpret_cast<_Float16*>(cold ? dev1_ptr(s_cold_out_) : d_hot_out_),
        cold ? rt_.helper_stream() : rt_.primary_stream());
}

hipError_t UkaEngine::record_m1_route(int layer) {
    const auto& lw = layers_[layer];
    const auto& cfg = model_.config();
    const int k = cfg.expert_used_count;
    return launch_exl3_m1_route(dev0_ptr(s_router_ids_), dev0_ptr(s_router_w_),
            k, cfg.expert_count, lw.m1_hot_slot, lw.m1_experts,
            d_m1_hot_, d_m1_hot_w_, d_m1_hot_count_,
            dev0_ptr(exl3_cold_args_), dev0_ptr(s_cold_w_), dev0_ptr(s_m1_cold_count_),
            dev0_ptr(s_m1_router_history_) + size_t(layer) * k, rt_.primary_stream());
}

void UkaEngine::record_m1_combine(float* residual) {
    const auto& cfg = model_.config();
    kernels::launch_moe_combine_and_gr_write_batch(d_sh_out_, d_hot_out_, dev0_ptr(s_cold_out_),
        d_m1_hot_count_ + 1, d_inject_, residual ? residual : d_R_, 1, cfg.embedding_length, cfg.hc_count, rt_.primary_stream());
}

void UkaEngine::record_dflash_hidden_tap(int layer, hipStream_t ps) {
    if (!d_dflash_cap_) return;
    const int dslot = dflash2_.tap_slot_for_layer(layer);
    if (dslot >= 0) {
        kernels::launch_dflash2_stream_mean(d_R_, d_dflash_cap_, 1,
            static_cast<int>(model_.config().embedding_length), dslot, spec_tap_count(), ps);
    }
}

bool UkaEngine::run_exl3_m1_gpu(int layer, std::string& err, float* residual) {
    const auto& lw = layers_[layer];
    auto ps = rt_.primary_stream(), hs = rt_.helper_stream();
    if (!exl3_status(record_m1_route(layer), err)) return false;

    if (lw.m1_has_cold) {
        // The helper reads this layer's mapped route and input after pre completes.
        // The primary waits before combining and before those buffers are reused.
        if (!exl3_status(hipEventRecord(ev_primary_, ps), err)) return false;
        hipSetDevice(rt_.helper().id);
        auto st = hipStreamWaitEvent(hs, ev_primary_, 0);
        if (st == hipSuccess) {
            st = m1_cold_graph_ ? hipGraphLaunch(m1_cold_graph_, hs) : record_exl3_m1_experts(true);
        }
        if (st == hipSuccess) st = hipEventRecord(ev_helper_, hs);
        hipSetDevice(rt_.primary().id);
        if (!exl3_status(st, err)) return false;
    }
    if (graphs_ready_) {
        if (!exl3_status(hipGraphLaunch(shared_graphs_[layer], ps), err)) return false;
    } else {
        record_layer_shared(layer, ps);
    }
    const auto hot_status = m1_hot_graph_ ? hipGraphLaunch(m1_hot_graph_, ps) : record_exl3_m1_experts(false);
    if (!exl3_status(hot_status, err)) return false;

    if (lw.m1_has_cold && !exl3_status(hipStreamWaitEvent(ps, ev_helper_, 0), err)) return false;
    record_m1_combine(residual);
    return true;
}

bool UkaEngine::upload_tensor(const std::string& name, DeviceTensor& dst, std::string& err) {
    if (exl3_) return upload_exl3_tensor(name, dst, err);
    const GgufTensor* t = model_.find(name);
    if (!t) {
        err = "Missing required tensor: " + name;
        return false;
    }
    lt_io_bytes_ += t->nbytes;
    // UKA_DIRECT_LOAD: read the shard range with O_DIRECT into pinned staging
    // (skips the page-cache round-trip + mmap fault serialization on ntfs3).
    const DirectReader* gdr = gguf_reader(t->shard_idx);
    auto stage_in = [&](void* dev) -> bool {
        auto fill = [&](uint8_t* buf, size_t off, size_t n) {
            if (!src_direct_copy(buf, t->ptr + off, n)) std::memcpy(buf, t->ptr + off, n);
        };
        return exl3_stage_upload(static_cast<uint8_t*>(dev), t->nbytes, fill, err);
    };

    // Automatic UKA_Q8 16B-aligned coalesced repack (512B contiguous wave load, 0 extra VRAM, 0 x-quant!)
    const bool do_repack = (std::getenv("UKA_NO_REPACK_Q8") == nullptr) &&
                           (t->type == TensorType::Q8_0) && (t->ndims == 2) &&
                           (name != "token_embd.weight") && ((t->dims[0] & 31) == 0);
    if (do_repack) {
        if (t->nbytes > repack_tmp_cap_) {
            if (repack_tmp_) {
                hipStreamSynchronize(rt_.primary_stream());
                hipFree(repack_tmp_);
                repack_tmp_ = nullptr;
                repack_tmp_cap_ = 0;
            }
            const size_t new_cap = std::max<size_t>(t->nbytes, 64ULL * 1024 * 1024);
            hipError_t st = hipMalloc(&repack_tmp_, new_cap);
            if (st != hipSuccess) { err = "hipMalloc(repack_tmp) failed for " + name; return false; }
            repack_tmp_cap_ = new_cap;
        }
        void* dst_p = nullptr;
        hipError_t st = hipMalloc(&dst_p, t->nbytes);
        if (st != hipSuccess) { err = "hipMalloc(repack) failed for " + name; return false; }
        if (gdr) {
            if (!stage_in(repack_tmp_)) { hipFree(dst_p); return false; }
            // repack kernel runs on primary_stream; drain the xfer DMAs first.
            hipStreamSynchronize(rt_.primary_xfer_stream());
            st = hipSuccess;
        } else {
            st = hipMemcpyAsync(repack_tmp_, t->ptr, t->nbytes, hipMemcpyHostToDevice, rt_.primary_stream());
        }
        if (st != hipSuccess) { hipFree(dst_p); err = "hipMemcpyAsync failed for " + name; return false; }
        kernels::launch_repack_q8_0_to_uka_q8(repack_tmp_, dst_p, static_cast<int>(t->dims[1]), static_cast<int>(t->dims[0]), rt_.primary_stream());
        dst.ptr = dst_p;
        dst.type = TensorType::UKA_Q8;
        dst.nbytes = t->nbytes;
        vram_allocs_.push_back(dst_p);
        if (load_hash_) load_hash_regions_.push_back({dst_p, t->nbytes, true});
        return true;
    }

    void* p = nullptr;
    hipError_t st = hipMalloc(&p, t->nbytes);
    if (st != hipSuccess) {
        err = "hipMalloc failed for " + name + ": " + hipGetErrorString(st);
        return false;
    }
    if (gdr) {
        if (!stage_in(p)) { hipFree(p); return false; }
        st = hipSuccess;
    } else {
        st = hipMemcpyAsync(p, t->ptr, t->nbytes, hipMemcpyHostToDevice, rt_.primary_stream());
    }
    if (st != hipSuccess) {
        hipFree(p);
        err = "hipMemcpyAsync failed for " + name + ": " + hipGetErrorString(st);
        return false;
    }
    dst.ptr = p;
    dst.type = t->type;
    dst.nbytes = t->nbytes;
    vram_allocs_.push_back(p);
    if (load_hash_) load_hash_regions_.push_back({p, t->nbytes, true});
    return true;
}

bool UkaEngine::open_expert_trace(const std::string& path, std::string& err) {
    if (expert_trace_fp_) {
        std::fclose(expert_trace_fp_);
        expert_trace_fp_ = nullptr;
    }
    if (path.empty()) return true;
    expert_trace_fp_ = std::fopen(path.c_str(), "w");
    if (!expert_trace_fp_) {
        err = "Failed to open expert trace file for writing: " + path;
        return false;
    }
    std::fprintf(expert_trace_fp_, "mode,pos,batch_T,layer,k_hot,k_cold,hot_uniq,cold_uniq,eids\n");
    std::fprintf(stderr, "[uka] Expert Routing Profiler enabled -> %s\n", path.c_str());
    return true;
}

bool UkaEngine::load(const std::string& model_dir, int max_seq, int hot_experts_per_layer, std::string& err, bool kv_int8, bool hot_uniform, const std::string& exl3_dir) {
    unload();
    LoadPhaseTimer lt;
    if (const char* e = std::getenv("UKA_DIRECT_LOAD")) direct_load_ = e[0] != '0';
    if (const char* e = std::getenv("UKA_LOAD_HASH")) load_hash_ = e[0] != '0';
    max_seq_ = max_seq;
    hot_per_layer_ = hot_experts_per_layer;
    kv_int8_ = kv_int8;
    // --hot-uniform is the reproducible-placement mode: keep the loaded
    // frequency profile read-only so marginal rank-`hot` experts cannot
    // reshuffle the hot/cold split between runs (a silent bit-level
    // nondeterminism source in greedy decode). NOTE: ranking still follows
    // the profile file — pin it with UKA_HOT_PROFILE for true reproducibility
    // (the placement fingerprint below makes any drift visible).
    if (hot_uniform) {
        save_profile_ = false;
        std::fprintf(stderr, "[uka] --hot-uniform: expert frequency profile frozen (no save)\n");
    }

    if (!rt_.init(err)) return false;
    std::fprintf(stderr, "[uka] Primary: %s (%s, %.2f GiB) | Helper: %s (%s)\n",
                 rt_.primary().name.c_str(), rt_.primary().arch.c_str(),
                 rt_.primary().vram_bytes / (1024.0 * 1024.0 * 1024.0),
                 rt_.has_helper() ? rt_.helper().name.c_str() : "none",
                 rt_.has_helper() ? rt_.helper().arch.c_str() : "-");
    lt.mark("rt_init");

    if (!tok_.load_from_gguf(model_dir, err)) return false;
    lt.mark("tokenizer");
    if (!model_.open(model_dir, err)) return false;
    double gguf_mib = 0.0;
    for (const auto& sh : model_.shards()) gguf_mib += sh.size / kMiB;
    lt.mark("gguf_open", gguf_mib);
    if (direct_load_) init_gguf_direct_readers();

    const auto& cfg = model_.config();
    const int H = static_cast<int>(cfg.embedding_length);
    const int FFN = static_cast<int>(cfg.expert_ffn_length);
    const int hc = static_cast<int>(cfg.hc_count);
    const int hc_dim = H * hc;
    const int n_layers = static_cast<int>(cfg.block_count);
    gdn_width_ = static_cast<int>(cfg.gdn_qkv_width());

    if (!exl3_dir.empty()) {
        exl3_ = std::make_unique<Exl3Checkpoint>();
        if (!exl3_->open(exl3_dir, err)) return false;
        if (!rt_.has_helper() || H != 2560 || n_layers != 48 || cfg.expert_count != 512 ||
            cfg.expert_used_count != 10 || FFN != 640 || hc != 4 || tok_.vocab_size() != 248320) {
            err = "EXL3 requires the Qwen3.8 Flash Next GGUF and both GPUs";
            return false;
        }
        // Kick off page-cache readahead for all shards + prepare per-VMA madvise bookkeeping
        // (shards are mmap'd lazily inside Exl3Checkpoint on first tensor access).
        std::error_code ec;
        exl3_dir_ = std::filesystem::weakly_canonical(exl3_dir, ec).string();
        if (exl3_dir_.empty()) exl3_dir_ = exl3_dir;
        exl3_shards_total_ = 0;
        for (const auto& e : std::filesystem::directory_iterator(exl3_dir_, ec)) {
            if (e.path().extension() == ".safetensors") ++exl3_shards_total_;
        }
        exl3_advised_vmas_.clear();
        if (direct_load_) init_exl3_direct_readers();
        else exl3_prefetch_th_ = std::thread(&UkaEngine::exl3_prefetch_files, this);
    }
    lt.mark("exl3_open");
    // 1. Upload global & dense layer weights + Hot Experts to R9700 VRAM FIRST
    //    (before hipHostRegister for 8060S, so hipMemcpyHostToDevice sees pure host pointers).
    hipSetDevice(rt_.primary().id);
    const size_t lt_b_global = lt_io_bytes_;
    if (!upload_tensor("token_embd.weight", w_token_embd_, err) ||
        !upload_tensor("output_hc_norm.weight", w_out_hc_norm_, err) ||
        !upload_tensor("output_hc_down.weight", w_out_hc_down_, err) ||
        !upload_tensor("output_hc_up.weight", w_out_hc_up_, err) ||
        !upload_tensor("output.weight", w_output_, err)) {
        return false;
    }
    lt.mark("global_upload", (lt_io_bytes_ - lt_b_global) / kMiB);

    const GgufTensor* ple_t = model_.find("per_layer_token_embd.weight");
    if (!ple_t) { err = "Missing per_layer_token_embd.weight"; return false; }
    if (ple_t->type != TensorType::IQ4_NL && ple_t->type != TensorType::Q8_0) {
        err = "Unsupported per_layer_token_embd.weight type"; return false;
    }
    ple_table_type_ = ple_t->type;
    // PLE table is ~27 GiB and decode touches 16 random rows per token; under page-cache
    // pressure the NTFS mmap degenerates into random page-fault stalls. Copy it once into
    // anonymous host RAM at load so compute_ple_host never touches the mmap again.
    // UKA_PLE_RAM_COPY=0 keeps the old mmap'd behavior.
    const char* ple_ram_env = std::getenv("UKA_PLE_RAM_COPY");
    const bool ple_ram_copy = !ple_ram_env || ple_ram_env[0] != '0';
    // UKA_DIRECT_LOAD=1: O_DIRECT the PLE table straight into host RAM, skipping
    // the page-cache round-trip (~2x on ntfs3). Skipped when the shard is
    // already >=90% resident so warm loads stay on the mmap path.
    DirectReader ple_dr;
    const bool ple_direct = ple_ram_copy && direct_load_ &&
        ple_t->shard_idx < model_.shards().size() &&
        ple_dr.open(model_.shards()[ple_t->shard_idx].path) && ple_dr.direct_ok() &&
        file_resident_fraction(model_.shards()[ple_t->shard_idx].path) < 0.9;
    if (ple_ram_copy) {
        void* raw = nullptr;
        const size_t align = ple_direct ? ple_dr.align() : 0;
        if (posix_memalign(&raw, 4096, ple_t->nbytes + align) == 0)
            ple_table_ram_ = static_cast<uint8_t*>(raw);
    }
    if (ple_table_ram_) {
        const auto ple_t0 = std::chrono::steady_clock::now();
        const int nt = std::min<int>(8, std::max<int>(1, static_cast<int>(std::thread::hardware_concurrency())));
        // Direct mode shifts the buffer so the tensor's file offset lands on a
        // device-aligned address; the head slack is covered by the extra bytes.
        ple_table_host_ = ple_table_ram_ +
            (ple_direct ? size_t(ple_t->data_offset & (ple_dr.align() - 1)) : 0);
        bool copied = ple_direct &&
            ple_dr.read_into_mt(const_cast<uint8_t*>(ple_table_host_),
                                ple_t->data_offset, ple_t->nbytes, nt);
        if (!copied) {
            const size_t slice = (ple_t->nbytes + size_t(nt) - 1) / size_t(nt);
            std::vector<std::thread> ple_workers;
            ple_workers.reserve(nt);
            for (int i = 0; i < nt; ++i) {
                const size_t off = size_t(i) * slice;
                const size_t len = std::min(slice, ple_t->nbytes - off);
                if (len) ple_workers.emplace_back([this, ple_t, off, len] {
                    std::memcpy(const_cast<uint8_t*>(ple_table_host_) + off, ple_t->ptr + off, len);
                });
            }
            for (auto& w : ple_workers) w.join();
        }
        // Release the page-cache pages the copy just faulted in.
        ::madvise(const_cast<uint8_t*>(ple_t->ptr), ple_t->nbytes, MADV_DONTNEED);
        std::fprintf(stderr, "[uka] PLE table resident in host RAM (%.2f GiB, %s in %.1fs; UKA_PLE_RAM_COPY=0 to disable)\n",
                     ple_t->nbytes / (1024.0 * 1024.0 * 1024.0), copied ? "O_DIRECT" : "copied",
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - ple_t0).count());
        std::fflush(stderr);
        if (load_hash_) load_hash_regions_.push_back({ple_table_host_, ple_t->nbytes, false});
    } else {
        ple_table_host_ = ple_t->ptr;
        if (ple_ram_copy) {
            std::fprintf(stderr, "[uka] WARNING: PLE RAM copy (%.2f GiB) allocation failed; falling back to mmap\n",
                         ple_t->nbytes / (1024.0 * 1024.0 * 1024.0));
            std::fflush(stderr);
        }
        ::madvise(const_cast<uint8_t*>(ple_t->ptr), ple_t->nbytes, MADV_WILLNEED);
    }
    lt.mark("ple_copy", ple_t->nbytes / kMiB);

    layers_.resize(n_layers);
    gdn_state_.assign(n_layers, nullptr);
    gdn_conv_state_.assign(n_layers, nullptr);
    k_cache_.assign(n_layers, nullptr);
    v_cache_.assign(n_layers, nullptr);
    k_cache_q8_.assign(n_layers, nullptr);
    k_scale_q8_.assign(n_layers, nullptr);
    v_cache_q8_.assign(n_layers, nullptr);
    v_scale_q8_.assign(n_layers, nullptr);
    idx_k_cache_.assign(n_layers, nullptr);
    // Placement input: UKA_HOT_PROFILE override, else the frozen committed
    // fixture (never the mutable learned file or the legacy qwen38_hot.bin).
    // Learned counts are written to profile_save_path_ instead.
    const char* pp = std::getenv("UKA_HOT_PROFILE");
    load_hot_profile(resolve_placement_profile(
        (pp && pp[0]) ? pp : nullptr,
        std::filesystem::current_path().string()));
    profile_save_path_ = kLearnedProfilePath;
    if (legacy_profile_shadowed(profile_path_)) {
        std::fprintf(stderr,
                     "[uka] WARNING: legacy %s exists but is no longer read; "
                     "placement uses %s (override: UKA_HOT_PROFILE)\n",
                     kLegacyProfilePath, profile_path_.c_str());
    }

    std::fprintf(stderr, "[uka] Uploading %d layers to R9700 VRAM (hot_experts/layer=%d, kv=%s)...\n",
                 n_layers, hot_per_layer_, kv_int8_ ? "INT8" : "FP16");
    std::fflush(stderr);
    const auto t_upload_start = std::chrono::steady_clock::now();

    // Precompute 8060S UMA shard ranges & the last layer touching each shard, so we can overlap
    // hipHostRegister(shard s) on 8060S immediately after R9700 finishes reading shard s!
    const size_t n_shards = model_.shards().size();
    std::vector<uint64_t> min_off(n_shards, UINT64_MAX);
    std::vector<uint64_t> max_end(n_shards, 0);
    std::vector<int> last_layer_for_shard(n_shards, -1);
    size_t uma_reg_bytes = 0;
    if (!exl3_ && rt_.has_helper()) {
        for (const auto& [name, t] : model_.tensors()) {
            if (name.find("_exps.weight") != std::string::npos) {
                min_off[t.shard_idx] = std::min(min_off[t.shard_idx], t.data_offset);
                max_end[t.shard_idx] = std::max(max_end[t.shard_idx], t.data_offset + t.nbytes);
            }
            if (name.rfind("blk.", 0) == 0) {
                const size_t dot = name.find('.', 4);
                if (dot != std::string::npos) {
                    const int lid = std::atoi(name.c_str() + 4);
                    if (lid >= 0 && lid < n_layers) {
                        last_layer_for_shard[t.shard_idx] = std::max(last_layer_for_shard[t.shard_idx], lid);
                    }
                }
            }
        }
    }

    // Compute per-layer hot-expert allocation:
    //   Default: Latency-Aware Non-Uniform Placement (optimizing critical-path E[max(T_R9700, T_8060S)]
    //   across all 48 layers within the exact same total VRAM slot budget = n_layers * hot_per_layer_).
    //   Falls back to uniform if --hot-uniform is passed or profile has no observations yet.
    const int n_exp_cfg = static_cast<int>(cfg.expert_count);
    const int n_hot_uniform = std::min<int>(std::max<int>(0, hot_per_layer_), n_exp_cfg);
    std::vector<int> layer_n_hot(n_layers, n_hot_uniform);
    if (!hot_uniform && n_hot_uniform > 0 && n_hot_uniform < n_exp_cfg) {
        uint64_t total_obs = 0;
        for (uint64_t c : expert_counts_) total_obs += c;
        if (total_obs > 0) {
            const int K = static_cast<int>(cfg.expert_used_count); // 10
            // Exact binomial critical-path expectation:
            //   R9700 runs (K - c) hot experts (~4 us each) in parallel with
            //   8060S running c cold experts (0 us if c==0, else 35 us sync + 18 us * c).
            double binom[16] = {};
            binom[0] = 1.0;
            for (int i = 1; i <= K && i < 16; ++i) {
                binom[i] = binom[i - 1] * double(K - i + 1) / double(i);
            }
            auto layer_lat = [&](double ph) -> double {
                ph = std::clamp(ph, 0.0, 1.0);
                const double pc = 1.0 - ph;
                double e = 0.0;
                double pc_pow = 1.0;
                for (int c = 0; c <= K && c < 16; ++c) {
                    const double ph_pow = std::pow(ph, K - c);
                    const double pr = binom[c] * pc_pow * ph_pow;
                    const double t_r9700 = double(K - c) * 4.0;
                    const double t_8060s = (c > 0) ? (35.0 + double(c) * 18.0) : 0.0;
                    e += pr * std::max(t_r9700, t_8060s);
                    pc_pow *= pc;
                }
                return e;
            };

            std::vector<std::vector<double>> cum(n_layers, std::vector<double>(n_exp_cfg + 1, 0.0));
            double uni_hit_sum = 0.0;
            for (int l = 0; l < n_layers; ++l) {
                std::vector<uint64_t> sc(expert_counts_.begin() + size_t(l) * n_exp_cfg,
                                         expert_counts_.begin() + size_t(l + 1) * n_exp_cfg);
                std::sort(sc.begin(), sc.end(), std::greater<uint64_t>());
                double ltot = 0.0;
                for (uint64_t v : sc) ltot += double(v);
                if (ltot <= 0.0) ltot = 1.0;
                double acc = 0.0;
                for (int r = 0; r < n_exp_cfg; ++r) {
                    acc += double(sc[r]) / ltot;
                    cum[l][r + 1] = std::min(1.0, acc);
                }
                uni_hit_sum += cum[l][n_hot_uniform];
            }

            // Greedy marginal critical-path latency saving allocation across all layers
            std::fill(layer_n_hot.begin(), layer_n_hot.end(), 0);
            std::vector<double> gain(n_layers, 0.0);
            for (int l = 0; l < n_layers; ++l) {
                gain[l] = layer_lat(cum[l][0]) - layer_lat(cum[l][1]);
            }
            const int total_budget = n_layers * n_hot_uniform;
            for (int s = 0; s < total_budget; ++s) {
                int best_l = 0;
                double best_g = -1e18;
                for (int l = 0; l < n_layers; ++l) {
                    if (layer_n_hot[l] < n_exp_cfg && gain[l] > best_g) {
                        best_g = gain[l];
                        best_l = l;
                    }
                }
                const int nh = ++layer_n_hot[best_l];
                gain[best_l] = (nh < n_exp_cfg) ? (layer_lat(cum[best_l][nh]) - layer_lat(cum[best_l][nh + 1])) : -1e18;
            }

            int min_h = n_exp_cfg, max_h = 0;
            double opt_hit_sum = 0.0;
            for (int l = 0; l < n_layers; ++l) {
                min_h = std::min(min_h, layer_n_hot[l]);
                max_h = std::max(max_h, layer_n_hot[l]);
                opt_hit_sum += cum[l][layer_n_hot[l]];
            }
            std::fprintf(stderr,
                         "[uka] Latency-aware hot-expert placement: %d slots (min=%d, max=%d/layer, avg hit %.2f%% -> %.2f%%)\n",
                         total_budget, min_h, max_h,
                         100.0 * uni_hit_sum / n_layers, 100.0 * opt_hit_sum / n_layers);
            std::fflush(stderr);
        }
    }

    // Compute max per-layer hot expert staged size for double-buffered pinned host staging
    auto align256 = [](size_t v) -> size_t { return (v + 255ULL) & ~255ULL; };
    size_t max_stage_bytes = 0;
    for (int l = 0; l < n_layers; ++l) {
        const int nh = layer_n_hot[l];
        if (exl3_ || nh <= 0) continue;
        std::string pfx = "blk." + std::to_string(l) + ".";
        const GgufTensor* tg = model_.find(pfx + "ffn_gate_exps.weight");
        const GgufTensor* tu = model_.find(pfx + "ffn_up_exps.weight");
        const GgufTensor* td = model_.find(pfx + "ffn_down_exps.weight");
        if (!tg || !tu || !td) continue;
        const size_t hg = align256(size_t(nh) * tensor_nbytes(tg->type, H, FFN));
        const size_t hu = align256(size_t(nh) * tensor_nbytes(tu->type, H, FFN));
        const size_t hd = align256(size_t(nh) * tensor_nbytes(td->type, FFN, H));
        max_stage_bytes = std::max(max_stage_bytes, hg + hu + hd);
    }

    uint8_t* stage_buf[2] = {nullptr, nullptr};
    hipEvent_t ev_stage[2] = {nullptr, nullptr};
    bool stage_in_use[2] = {false, false};
    if (max_stage_bytes > 0) {
        for (int b = 0; b < 2; ++b) {
            if (hipHostMalloc(&stage_buf[b], max_stage_bytes, hipHostMallocDefault) != hipSuccess) {
                stage_buf[b] = nullptr;
            }
            if (stage_buf[b]) {
                const hipError_t est = hipEventCreateWithFlags(&ev_stage[b], hipEventDisableTiming);
                if (est != hipSuccess) {
                    // No completion event -> staging buffer unusable; fall back to sync copies.
                    std::fprintf(stderr, "[uka] WARNING: hipEventCreateWithFlags failed (%s); disabling staged upload\n",
                                 hipGetErrorString(est));
                    std::fflush(stderr);
                    hipHostFree(stage_buf[b]);
                    stage_buf[b] = nullptr;
                    ev_stage[b] = nullptr;
                }
            }
        }
    }
    auto cleanup_load_tmp = [&]() {
        hipSetDevice(rt_.primary().id);
        for (int b = 0; b < 2; ++b) {
            if (ev_stage[b]) { hipEventDestroy(ev_stage[b]); ev_stage[b] = nullptr; }
            if (stage_buf[b]) { hipHostFree(stage_buf[b]); stage_buf[b] = nullptr; }
        }
        if (repack_tmp_) {
            hipFree(repack_tmp_);
            repack_tmp_ = nullptr;
            repack_tmp_cap_ = 0;
        }
    };

    // Background 8060S UMA registration threads (launched per shard as soon as R9700 finishes reading it)
    struct UmaChunk { void* host; void* dev; size_t len; };
    std::vector<std::vector<UmaChunk>> shard_regs(n_shards);
    std::vector<std::mutex> shard_regs_mu(n_shards);
    std::vector<int> shard_nchunks(n_shards, 0);
    std::vector<std::string> shard_reg_err(n_shards);
    std::vector<std::mutex> shard_err_mu(n_shards);
    std::vector<bool> shard_reg_launched(n_shards, false);
    std::vector<std::thread> uma_threads;
    constexpr uint64_t kPage = 4096;
    const int pin_chunks = [] {
        const char* e = std::getenv("UKA_PIN_CHUNKS");
        const int v = e ? std::atoi(e) : 4;
        return std::max(1, std::min(32, v));
    }();

    auto launch_shard_uma_pin = [&](size_t s) {
        if (!rt_.has_helper() || shard_reg_launched[s] || min_off[s] >= max_end[s]) return;
        shard_reg_launched[s] = true;
        const auto& sh = model_.shards()[s];
        const uint64_t reg_beg = min_off[s] & ~(kPage - 1);
        const uint64_t reg_end = std::min<uint64_t>(sh.size, (max_end[s] + kPage - 1) & ~(kPage - 1));
        const size_t reg_len = static_cast<size_t>(reg_end - reg_beg);
        void* reg_ptr = static_cast<uint8_t*>(sh.base) + reg_beg;
        uma_reg_bytes += reg_len;
        std::fprintf(stderr, "[uka] Pinning shard %zu experts for 8060S UMA (%.2f GiB, async, chunks=%d)...\n",
                     s, reg_len / (1024.0 * 1024.0 * 1024.0), pin_chunks);
        std::fflush(stderr);
        const int helper_id = rt_.helper().id;
        const size_t chunk_len = ((reg_len / pin_chunks) + kPage - 1) & ~(kPage - 1);
        const int nc = static_cast<int>((reg_len + chunk_len - 1) / chunk_len);
        shard_nchunks[s] = nc;
        for (int c = 0; c < nc; ++c) {
            const size_t off = size_t(c) * chunk_len;
            const size_t len = std::min(chunk_len, reg_len - off);
            void* ptr = static_cast<uint8_t*>(reg_ptr) + off;
            uma_threads.emplace_back([&, s, ptr, len, helper_id]() {
                madvise(ptr, len, MADV_WILLNEED);
                hipSetDevice(helper_id);
                std::string local_err;
                if (!rt_.register_uma_region(ptr, len, local_err)) {
                    std::lock_guard<std::mutex> lk(shard_err_mu[s]);
                    if (shard_reg_err[s].empty()) shard_reg_err[s] = local_err;
                    return;
                }
                void* dev_p = nullptr;
                hipError_t gst = hipHostGetDevicePointer(&dev_p, ptr, 0);
                if (gst != hipSuccess || !dev_p) {
                    std::lock_guard<std::mutex> lk(shard_err_mu[s]);
                    if (shard_reg_err[s].empty())
                        shard_reg_err[s] = std::string("hipHostGetDevicePointer failed for shard: ") + hipGetErrorString(gst);
                    return;
                }
                std::lock_guard<std::mutex> lk(shard_regs_mu[s]);
                shard_regs[s].push_back({ptr, dev_p, len});
                if (shard_regs[s].size() == size_t(shard_nchunks[s])) {
                    std::fprintf(stderr, "[uka] shard %zu pin done (%.1fs)\n", s,
                                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t_upload_start).count());
                    std::fflush(stderr);
                }
            });
        }
    };

    const int n_copy_threads = std::min<int>(16, std::max<int>(1, static_cast<int>(std::thread::hardware_concurrency())));
    int stage_idx = 0;
    const size_t lt_b_layers = lt_io_bytes_;
    lt.mark("layer_setup");

    for (int l = 0; l < n_layers; ++l) {
        auto& lw = layers_[l];
        std::string pfx = "blk." + std::to_string(l) + ".";
        lw.is_qsa = ((l + 1) % static_cast<int>(cfg.full_attention_interval) == 0);

        if (!upload_tensor(pfx + "hc_attn_norm.weight", lw.hc_attn_norm, err) ||
            !upload_tensor(pfx + "hc_attn_down.weight", lw.hc_attn_down, err) ||
            !upload_tensor(pfx + "hc_attn_up.weight", lw.hc_attn_up, err) ||
            !upload_tensor(pfx + "hc_attn_inject.weight", lw.hc_attn_inject, err) ||
            !upload_tensor(pfx + "hc_ffn_norm.weight", lw.hc_ffn_norm, err) ||
            !upload_tensor(pfx + "hc_ffn_down.weight", lw.hc_ffn_down, err) ||
            !upload_tensor(pfx + "hc_ffn_up.weight", lw.hc_ffn_up, err) ||
            !upload_tensor(pfx + "hc_ffn_inject.weight", lw.hc_ffn_inject, err) ||
            !upload_tensor(pfx + "ffn_gate_inp.weight", lw.ffn_gate_inp, err) ||
            !upload_tensor(pfx + "ffn_gate_inp_shexp.weight", lw.ffn_gate_inp_shexp, err) ||
            !upload_tensor(pfx + "ffn_gate_shexp.weight", lw.ffn_gate_shexp, err) ||
            !upload_tensor(pfx + "ffn_up_shexp.weight", lw.ffn_up_shexp, err) ||
            !upload_tensor(pfx + "ffn_down_shexp.weight", lw.ffn_down_shexp, err)) {
            for (auto& th : uma_threads) if (th.joinable()) th.join();
            cleanup_load_tmp();
            return false;
        }

        if (lw.is_qsa) {
            if (!upload_tensor(pfx + "attn_q.weight", lw.attn_q, err) ||
                !upload_tensor(pfx + "attn_k.weight", lw.attn_k, err) ||
                !upload_tensor(pfx + "attn_v.weight", lw.attn_v, err) ||
                !upload_tensor(pfx + "attn_q_norm.weight", lw.attn_q_norm, err) ||
                !upload_tensor(pfx + "attn_k_norm.weight", lw.attn_k_norm, err) ||
                !upload_tensor(pfx + "attn_output.weight", lw.attn_output, err)) {
                for (auto& th : uma_threads) if (th.joinable()) th.join();
                cleanup_load_tmp();
                return false;
            }
            if (model_.find(pfx + "indexer.q_proj.weight") != nullptr) {
                if (!upload_tensor(pfx + "indexer.q_proj.weight", lw.idx_q_proj, err) ||
                    !upload_tensor(pfx + "indexer.k_proj.weight", lw.idx_k_proj, err) ||
                    !upload_tensor(pfx + "indexer.q_norm.weight", lw.idx_q_norm, err) ||
                    !upload_tensor(pfx + "indexer.k_norm.weight", lw.idx_k_norm, err)) {
                    for (auto& th : uma_threads) if (th.joinable()) th.join();
                    cleanup_load_tmp();
                    return false;
                }
                const size_t idx_k_elems = size_t((max_seq_ + 3) / 4) * cfg.indexer_key_length;
                if (!alloc_vram(idx_k_cache_[l], idx_k_elems, vram_allocs_, err)) {
                    for (auto& th : uma_threads) if (th.joinable()) th.join();
                    cleanup_load_tmp();
                    return false;
                }
                lw.has_indexer = true;
            }
            const size_t kv_elems = size_t(cfg.head_count_kv) * max_seq_ * cfg.key_length;
            if (kv_int8_) {
                const size_t sc_elems = size_t(cfg.head_count_kv) * max_seq_ * (cfg.key_length / 32);
                if (!alloc_vram(k_cache_q8_[l], kv_elems, vram_allocs_, err) ||
                    !alloc_vram(k_scale_q8_[l], sc_elems, vram_allocs_, err) ||
                    !alloc_vram(v_cache_q8_[l], kv_elems, vram_allocs_, err) ||
                    !alloc_vram(v_scale_q8_[l], sc_elems, vram_allocs_, err)) {
                    for (auto& th : uma_threads) if (th.joinable()) th.join();
                    cleanup_load_tmp();
                    return false;
                }
            } else {
                if (!alloc_vram(k_cache_[l], kv_elems, vram_allocs_, err) ||
                    !alloc_vram(v_cache_[l], kv_elems, vram_allocs_, err)) {
                    for (auto& th : uma_threads) if (th.joinable()) th.join();
                    cleanup_load_tmp();
                    return false;
                }
            }
        } else {
            if (!upload_tensor(pfx + "attn_qkv.weight", lw.attn_qkv, err) ||
                !upload_tensor(pfx + "attn_gate.weight", lw.attn_gate, err) ||
                !upload_tensor(pfx + "ssm_conv1d.weight", lw.ssm_conv1d, err) ||
                !upload_tensor(pfx + "ssm_alpha.weight", lw.ssm_alpha, err) ||
                !upload_tensor(pfx + "ssm_beta.weight", lw.ssm_beta, err) ||
                !upload_tensor(pfx + "ssm_dt.bias", lw.ssm_dt_bias, err) ||
                !upload_tensor(pfx + "ssm_a", lw.ssm_a, err) ||
                !upload_tensor(pfx + "ssm_norm.weight", lw.ssm_norm, err) ||
                !upload_tensor(pfx + "ssm_out.weight", lw.ssm_out, err)) {
                for (auto& th : uma_threads) if (th.joinable()) th.join();
                cleanup_load_tmp();
                return false;
            }
            const size_t st_elems = size_t(cfg.ssm_state_size) * cfg.ssm_time_step_rank * cfg.ssm_state_size;
            const size_t cv_elems = size_t(gdn_width_) * (cfg.ssm_conv_kernel - 1);
            if (!alloc_vram(gdn_state_[l], st_elems, vram_allocs_, err) ||
                !alloc_vram(gdn_conv_state_[l], cv_elems, vram_allocs_, err)) {
                for (auto& th : uma_threads) if (th.joinable()) th.join();
                cleanup_load_tmp();
                return false;
            }
        }

        if (cfg.is_ple_layer(static_cast<uint32_t>(l))) {
            lw.has_ple = true;
            if (!upload_tensor(pfx + "ple_key.weight", lw.ple_key, err) ||
                !upload_tensor(pfx + "ple_value.weight", lw.ple_value, err) ||
                !upload_tensor(pfx + "ple_norm_key.weight", lw.ple_norm_key, err) ||
                !upload_tensor(pfx + "ple_norm_query.weight", lw.ple_norm_query, err) ||
                !upload_tensor(pfx + "ple_norm_conv.weight", lw.ple_norm_conv, err) ||
                !upload_tensor(pfx + "ple_conv1d.weight", lw.ple_conv1d, err)) {
                for (auto& th : uma_threads) if (th.joinable()) th.join();
                cleanup_load_tmp();
                return false;
            }
            if (!alloc_vram(ple_hist_dev_, size_t(hc_dim) * 9, vram_allocs_, err)) {
                for (auto& th : uma_threads) if (th.joinable()) th.join();
                cleanup_load_tmp();
                return false;
            }
        }

        if (exl3_) {
            const int next_hot = (l + 1 < n_layers) ? layer_n_hot[l + 1] : -1;
            if (!upload_exl3_experts(l, layer_n_hot[l], next_hot, err)) return false;
            continue;
        }
        // Routed experts metadata + upload hot subset to R9700 VRAM (double-buffered pinned + multi-thread gather!)
        const GgufTensor* tg = model_.find(pfx + "ffn_gate_exps.weight");
        const GgufTensor* tu = model_.find(pfx + "ffn_up_exps.weight");
        const GgufTensor* td = model_.find(pfx + "ffn_down_exps.weight");
        if (!tg || !tu || !td) {
            err = "Missing routed expert tensors at layer " + std::to_string(l);
            for (auto& th : uma_threads) if (th.joinable()) th.join();
            cleanup_load_tmp();
            return false;
        }

        lw.exp_gate_type = tg->type;
        lw.exp_up_type   = tu->type;
        lw.exp_down_type = td->type;
        lw.exp_gate_stride = tensor_nbytes(tg->type, H, FFN);
        lw.exp_up_stride   = tensor_nbytes(tu->type, H, FFN);
        lw.exp_down_stride = tensor_nbytes(td->type, FFN, H);
        lw.cold_gate_base = tg->ptr;
        lw.cold_up_base   = tu->ptr;
        lw.cold_down_base = td->ptr;

        lw.hot_slot.assign(cfg.expert_count, -1);
        const int n_hot = layer_n_hot[l];
        if (n_hot > 0) {
            std::vector<int> order(cfg.expert_count);
            std::iota(order.begin(), order.end(), 0);
            const uint64_t* lcounts = expert_counts_.data() + size_t(l) * cfg.expert_count;
            if (n_hot < static_cast<int>(cfg.expert_count)) {
                std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                    return lcounts[a] > lcounts[b];
                });
            }
            for (int slot = 0; slot < n_hot; ++slot) {
                lw.hot_slot[order[slot]] = slot;
            }

            const size_t hg_bytes = align256(size_t(n_hot) * lw.exp_gate_stride);
            const size_t hu_bytes = align256(size_t(n_hot) * lw.exp_up_stride);
            const size_t hd_bytes = align256(size_t(n_hot) * lw.exp_down_stride);
            const size_t total_hot_bytes = hg_bytes + hu_bytes + hd_bytes;

            void* hot_base = nullptr;
            hipError_t mst = hipMalloc(&hot_base, total_hot_bytes);
            if (mst != hipSuccess) {
                err = std::string("hipMalloc(hot_experts) failed at layer ") + std::to_string(l) + ": " + hipGetErrorString(mst);
                for (auto& th : uma_threads) if (th.joinable()) th.join();
                cleanup_load_tmp();
                return false;
            }
            vram_allocs_.push_back(hot_base);
            if (load_hash_) load_hash_regions_.push_back({hot_base, total_hot_bytes, true});
            lw.hot_gate_vram = hot_base;
            lw.hot_up_vram   = static_cast<uint8_t*>(hot_base) + hg_bytes;
            lw.hot_down_vram = static_cast<uint8_t*>(hot_base) + hg_bytes + hu_bytes;

            if (stage_buf[0] && stage_buf[1] && total_hot_bytes <= max_stage_bytes) {
                const int b = stage_idx;
                if (stage_in_use[b]) {
                    const hipError_t sst = hipEventSynchronize(ev_stage[b]);
                    if (sst != hipSuccess) {
                        err = std::string("hipEventSynchronize(ev_stage) failed at layer ") + std::to_string(l) +
                              ": " + hipGetErrorString(sst);
                        for (auto& th : uma_threads) if (th.joinable()) th.join();
                        cleanup_load_tmp();
                        return false;
                    }
                    stage_in_use[b] = false;
                }
                uint8_t* dst_g = stage_buf[b];
                uint8_t* dst_u = dst_g + hg_bytes;
                uint8_t* dst_d = dst_u + hu_bytes;
                const int nt = std::min(n_copy_threads, n_hot);
                auto gcopy = [this](uint8_t* d, const uint8_t* s, size_t n) {
                    if (!src_direct_copy(d, s, n)) std::memcpy(d, s, n);
                };
                std::vector<std::thread> workers;
                workers.reserve(nt);
                for (int tid = 0; tid < nt; ++tid) {
                    const int s0 = (n_hot * tid) / nt;
                    const int s1 = (n_hot * (tid + 1)) / nt;
                    workers.emplace_back([&, s0, s1, dst_g, dst_u, dst_d]() {
                        for (int slot = s0; slot < s1; ++slot) {
                            const int eid = order[slot];
                            gcopy(dst_g + size_t(slot) * lw.exp_gate_stride,
                                  tg->ptr + size_t(eid) * lw.exp_gate_stride, lw.exp_gate_stride);
                            gcopy(dst_u + size_t(slot) * lw.exp_up_stride,
                                  tu->ptr + size_t(eid) * lw.exp_up_stride, lw.exp_up_stride);
                            gcopy(dst_d + size_t(slot) * lw.exp_down_stride,
                                  td->ptr + size_t(eid) * lw.exp_down_stride, lw.exp_down_stride);
                        }
                    });
                }
                for (auto& w : workers) w.join();
                const hipError_t cst = hipMemcpyAsync(hot_base, stage_buf[b], total_hot_bytes,
                                                    hipMemcpyHostToDevice, rt_.primary_xfer_stream());
                if (cst != hipSuccess) {
                    err = std::string("hipMemcpyAsync(hot_experts, ") + std::to_string(total_hot_bytes) +
                          " bytes) failed at layer " + std::to_string(l) + ": " + hipGetErrorString(cst);
                    for (auto& th : uma_threads) if (th.joinable()) th.join();
                    cleanup_load_tmp();
                    return false;
                }
                const hipError_t est = hipEventRecord(ev_stage[b], rt_.primary_xfer_stream());
                if (est != hipSuccess) {
                    err = std::string("hipEventRecord(ev_stage) failed at layer ") + std::to_string(l) +
                          ": " + hipGetErrorString(est);
                    for (auto& th : uma_threads) if (th.joinable()) th.join();
                    cleanup_load_tmp();
                    return false;
                }
                stage_in_use[b] = true;
                stage_idx = 1 - b;
            } else {
                for (int slot = 0; slot < n_hot; ++slot) {
                    const int eid = order[slot];
                    hipError_t cst = hipMemcpy(static_cast<uint8_t*>(lw.hot_gate_vram) + size_t(slot) * lw.exp_gate_stride,
                              tg->ptr + size_t(eid) * lw.exp_gate_stride, lw.exp_gate_stride, hipMemcpyHostToDevice);
                    if (cst == hipSuccess)
                        cst = hipMemcpy(static_cast<uint8_t*>(lw.hot_up_vram)   + size_t(slot) * lw.exp_up_stride,
                              tu->ptr + size_t(eid) * lw.exp_up_stride,   lw.exp_up_stride,   hipMemcpyHostToDevice);
                    if (cst == hipSuccess)
                        cst = hipMemcpy(static_cast<uint8_t*>(lw.hot_down_vram) + size_t(slot) * lw.exp_down_stride,
                              td->ptr + size_t(eid) * lw.exp_down_stride, lw.exp_down_stride, hipMemcpyHostToDevice);
                    if (cst != hipSuccess) {
                        err = std::string("hipMemcpy(hot_experts) failed at layer ") + std::to_string(l) +
                              " slot " + std::to_string(slot) + " (expert " + std::to_string(eid) +
                              "): " + hipGetErrorString(cst);
                        for (auto& th : uma_threads) if (th.joinable()) th.join();
                        cleanup_load_tmp();
                        return false;
                    }
                }
            }
        }

        // Deferred: pins launch AFTER upload completes — concurrent pin+fault contention
        // on the same mm drops register throughput ~10x (measured ~260MB/s vs 2.6GB/s standalone).
        if ((l & 7) == 7 || l == n_layers - 1) {
            std::fprintf(stderr, "[uka] upload progress: layer %d/%d (%.1fs)\n", l + 1, n_layers,
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - t_upload_start).count());
            std::fflush(stderr);
        }
    }

    // Placement fingerprint: the hot/cold expert split is a load-time input
    // (ranked by the shared mutable profile file) that silently changes
    // outputs. Hash it so drift across launches is visible in stderr.
    {
        uint64_t fp = 1469598103934665603ULL;
        for (int l = 0; l < n_layers; ++l) {
            fp = (fp ^ uint64_t(layer_n_hot[l])) * 1099511628211ULL;
            for (int32_t s : layers_[l].hot_slot) {
                fp = (fp ^ uint32_t(s)) * 1099511628211ULL;
            }
        }
        ckpt_placement_ = fp;
        std::fprintf(stderr, "[uka] hot placement fingerprint=%016llx (profile=%s)\n",
                     (unsigned long long)fp, profile_path_.c_str());
    }

    if (const hipError_t st = hipStreamSynchronize(rt_.primary_stream()); st != hipSuccess) {
        err = std::string("hipStreamSynchronize(primary) failed after weight upload: ") + hipGetErrorString(st);
        for (auto& th : uma_threads) if (th.joinable()) th.join();
        cleanup_load_tmp();
        return false;
    }
    if (const hipError_t st = hipStreamSynchronize(rt_.primary_xfer_stream()); st != hipSuccess) {
        err = std::string("hipStreamSynchronize(primary_xfer) failed after weight upload: ") + hipGetErrorString(st);
        for (auto& th : uma_threads) if (th.joinable()) th.join();
        cleanup_load_tmp();
        return false;
    }
    cleanup_load_tmp();
    const double t_upload_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_upload_start).count();
    lt.mark("layer_upload", (lt_io_bytes_ - lt_b_layers) / kMiB);

    // Launch any remaining shards that weren't triggered inside the loop, then join all 8060S UMA pin threads
    if (!exl3_ && rt_.has_helper()) {
        for (size_t s = 0; s < n_shards; ++s) {
            launch_shard_uma_pin(s);
        }
        for (auto& th : uma_threads) {
            if (th.joinable()) th.join();
        }
        for (size_t s = 0; s < n_shards; ++s) {
            if (!shard_reg_err[s].empty()) {
                err = shard_reg_err[s];
                return false;
            }
            for (const auto& ch : shard_regs[s]) uma_registered_.push_back(ch.host);
            if (load_hash_)
                for (const auto& ch : shard_regs[s]) load_hash_regions_.push_back({ch.host, ch.len, false});
        }
        // Post-pin mitigation: immediately after ~75 GiB of expert ranges are
        // registered for 8060S UMA, subsequent HIP ops have been observed to
        // crawl (~5s/op, looks like a load hang and trips job timeouts). The
        // crawl is transient and correlates with teardown/allocation convoys
        // in the driver while it digests the new mappings. Every non-registered
        // shard byte has already been H2D-copied by this point, so the
        // page-cache pages under the mmap outside the registered span are dead
        // weight; dropping them here shrinks the resident footprint the driver
        // has to juggle and empirically avoids the crawl. The pages refault
        // from disk on demand if anything later touches them, so this is safe.
        // UKA_FREE_UPLOADED_PAGES=0 disables.
        if (!std::getenv("UKA_FREE_UPLOADED_PAGES") ||
            std::getenv("UKA_FREE_UPLOADED_PAGES")[0] != '0') {
            for (size_t s = 0; s < n_shards; ++s) {
                const auto& sh = model_.shards()[s];
                const uint64_t reg_beg = (min_off[s] == UINT64_MAX)
                    ? 0 : (min_off[s] & ~(kPage - 1));
                const uint64_t reg_end = (min_off[s] >= max_end[s])
                    ? 0 : std::min<uint64_t>(sh.size, (max_end[s] + kPage - 1) & ~(kPage - 1));
                ::madvise(sh.base, static_cast<size_t>(reg_beg), MADV_DONTNEED);
                if (reg_end < sh.size) {
                    ::madvise(static_cast<uint8_t*>(sh.base) + reg_end,
                              static_cast<size_t>(sh.size - reg_end), MADV_DONTNEED);
                }
            }
        }
        // Remap every layer's cold expert pointer to 8060S device virtual address.
        // FAIL-FAST: passing an unregistered host pointer to the non-XNACK 8060S hangs the GPU.
        auto to_dev1 = [&](const GgufTensor* t, const std::string& name, const void*& out) -> bool {
            if (!t || !t->ptr || t->shard_idx >= shard_regs.size()) {
                err = "8060S UMA remap failed: cold expert tensor missing or unmapped: " + name;
                return false;
            }
            const uint32_t s = t->shard_idx;
            const uintptr_t p = reinterpret_cast<uintptr_t>(t->ptr);
            for (const auto& ch : shard_regs[s]) {
                const uintptr_t b = reinterpret_cast<uintptr_t>(ch.host);
                if (p >= b && p < b + ch.len) {
                    out = static_cast<const uint8_t*>(ch.dev) + (p - b);
                    return true;
                }
            }
            err = "8060S UMA remap failed: " + name + " host pointer is outside all " +
                  std::to_string(shard_regs[s].size()) + " registered chunk(s) of shard " +
                  std::to_string(s) +
                  " (refusing to pass an unregistered CPU pointer to the non-XNACK 8060S)";
            return false;
        };
        for (int l = 0; l < n_layers; ++l) {
            std::string pfx = "blk." + std::to_string(l) + ".";
            if (!to_dev1(model_.find(pfx + "ffn_gate_exps.weight"), pfx + "ffn_gate_exps.weight", layers_[l].cold_gate_base) ||
                !to_dev1(model_.find(pfx + "ffn_up_exps.weight"),   pfx + "ffn_up_exps.weight",   layers_[l].cold_up_base) ||
                !to_dev1(model_.find(pfx + "ffn_down_exps.weight"), pfx + "ffn_down_exps.weight", layers_[l].cold_down_base)) {
                return false;
            }
        }
        const double t_total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_upload_start).count();
        std::fprintf(stderr, "[uka] 8060S UMA zero-copy expert registration succeeded (upload=%.2fs, total=%.2fs)\n",
                     t_upload_s, t_total_s);
        std::fflush(stderr);
        hipSetDevice(rt_.primary().id);
    }
    lt.mark("uma_register", uma_reg_bytes / kMiB);

    // Zero-host-sync decode is only valid when every selected expert is resident.
    // Keep it opt-out so UKA_DEVICE_MOE=0 can reproduce the old host-partitioned path.
    {
        const char* dm_env = std::getenv("UKA_DEVICE_MOE");
        bool supported = !exl3_ && (!dm_env || dm_env[0] != '0');
        for (int l = 0; l < n_layers; ++l) {
            const auto& lw0 = layers_[l];
            const bool stage1_ok =
                (lw0.exp_gate_type == TensorType::Q4_K   && lw0.exp_up_type == TensorType::Q4_K) ||
                (lw0.exp_gate_type == TensorType::IQ4_XS && lw0.exp_up_type == TensorType::IQ4_XS) ||
                (lw0.exp_gate_type == TensorType::Q5_K   && lw0.exp_up_type == TensorType::Q5_K);
            const bool down_ok =
                lw0.exp_down_type == TensorType::Q5_K || lw0.exp_down_type == TensorType::Q6_K ||
                lw0.exp_down_type == TensorType::Q5_1 || lw0.exp_down_type == TensorType::Q8_0 ||
                lw0.exp_down_type == TensorType::Q4_K;
            if (layer_n_hot[l] != n_exp_cfg || !stage1_ok || !down_ok) supported = false;
        }
        device_moe_decode_ = supported;
        if (device_moe_decode_) {
            std::fprintf(stderr, "[uka] device-dispatched all-hot MoE decode enabled (UKA_DEVICE_MOE=0 disables)\n");
        }
    }

    const char* sparse_env = std::getenv("UKA_QSA_SPARSE");
    decode_index_enabled_ = kv_int8_ && unsigned(max_seq_) > cfg.indexer_top_k &&
        (!sparse_env || sparse_env[0] != '0') && cfg.indexer_key_length == 128 &&
        cfg.indexer_head_count == 4 && std::any_of(layers_.begin(), layers_.end(),
            [](const auto& layer) { return layer.has_indexer; });
    if (decode_index_enabled_ &&
        (!alloc_vram(d_idx_raw_, 4 * 128, vram_allocs_, err) ||
         !alloc_vram(d_idx_query_, 4 * 128, vram_allocs_, err) ||
         !alloc_vram(d_idx_scores_, (max_seq_ + 31) / 32, vram_allocs_, err) ||
         !alloc_vram(d_idx_tiles_, kernels::kMaxSparseTiles, vram_allocs_, err))) return false;

    // 3. Allocate R9700 scratch buffers
    if (!alloc_vram(d_x_q8_, gdn_width_, vram_allocs_, err) ||
        !alloc_vram(d_x_d_,  gdn_width_ / 32, vram_allocs_, err) ||
        !alloc_vram(d_R_, hc_dim, vram_allocs_, err) ||
        !alloc_vram(d_xn_, hc_dim, vram_allocs_, err) ||
        !alloc_vram(d_lo_, cfg.hc_low_rank, vram_allocs_, err) ||
        !alloc_vram(d_gate_hc_, hc_dim, vram_allocs_, err) ||
        !alloc_vram(d_mixed_, H, vram_allocs_, err) ||
        !alloc_vram(d_block_out_, H, vram_allocs_, err) ||
        !alloc_vram(d_inject_, hc, vram_allocs_, err) ||
        !alloc_vram(d_qkv_, gdn_width_, vram_allocs_, err) ||
        !alloc_vram(d_h_, gdn_width_, vram_allocs_, err) ||
        !alloc_vram(d_z_, cfg.ssm_inner_size, vram_allocs_, err) ||
        !alloc_vram(d_y_, cfg.ssm_inner_size, vram_allocs_, err) ||
        !alloc_vram(d_alpha_, cfg.ssm_time_step_rank, vram_allocs_, err) ||
        !alloc_vram(d_beta_, cfg.ssm_time_step_rank, vram_allocs_, err) ||
        !alloc_vram(d_gdn_gate_, cfg.ssm_time_step_rank, vram_allocs_, err) ||
        !alloc_vram(d_gdn_decode_ctr_, cfg.ssm_time_step_rank, vram_allocs_, err) ||
        !alloc_vram(d_q_full_, cfg.head_count * 2 * cfg.key_length, vram_allocs_, err) ||
        !alloc_vram(d_q_fp16_, cfg.head_count * cfg.key_length, vram_allocs_, err) ||
        !alloc_vram(d_k_raw_, cfg.head_count_kv * cfg.key_length, vram_allocs_, err) ||
        !alloc_vram(d_v_raw_, cfg.head_count_kv * cfg.value_length, vram_allocs_, err) ||
        !alloc_vram(d_attn_out_, cfg.head_count * cfg.value_length, vram_allocs_, err) ||
        !alloc_vram(d_ple_emb_, H, vram_allocs_, err) ||
        !alloc_vram(d_ple_key_, hc_dim, vram_allocs_, err) ||
        !alloc_vram(d_ple_qry_, hc_dim, vram_allocs_, err) ||
        !alloc_vram(d_ple_val_, H, vram_allocs_, err) ||
        !alloc_vram(d_ple_g_, hc, vram_allocs_, err) ||
        !alloc_vram(d_ple_gated_, hc_dim, vram_allocs_, err) ||
        !alloc_vram(d_ple_norm_, hc_dim, vram_allocs_, err) ||
        !alloc_vram(d_router_logits_, cfg.expert_count, vram_allocs_, err) ||
        !alloc_vram(d_router_ids_, 16, vram_allocs_, err) ||
        !alloc_vram(d_router_w_, 16, vram_allocs_, err) ||
        !alloc_vram(d_x_fp16_, H, vram_allocs_, err) ||
        !alloc_vram(d_sh_gate_, FFN, vram_allocs_, err) ||
        !alloc_vram(d_sh_up_, FFN, vram_allocs_, err) ||
        !alloc_vram(d_sh_out_, H, vram_allocs_, err) ||
        !alloc_vram(d_hot_inter_, cfg.expert_used_count * FFN, vram_allocs_, err) ||
        !alloc_vram(d_hot_out_, H, vram_allocs_, err) ||
        !alloc_vram(d_x_q8_1_, size_t(hc_dim / 32), vram_allocs_, err) ||
        !alloc_vram(d_qsa_part_o_, size_t(kernels::kQsaDecodeSplits) * cfg.head_count * cfg.value_length, vram_allocs_, err) ||
        !alloc_vram(d_qsa_part_m_, size_t(kernels::kQsaDecodeSplits) * cfg.head_count, vram_allocs_, err) ||
        !alloc_vram(d_qsa_part_l_, size_t(kernels::kQsaDecodeSplits) * cfg.head_count, vram_allocs_, err) ||
        !alloc_vram(d_logits_, tok_.vocab_size(), vram_allocs_, err) ||
        !alloc_vram(d_tok_hist_, tok_.vocab_size(), vram_allocs_, err) ||
        !alloc_vram(d_pen_logits_, tok_.vocab_size(), vram_allocs_, err) ||
        !alloc_vram(d_hist_ops_, size_t(2) * kHistOpCap, vram_allocs_, err)) {
        return false;
    }

    if (device_moe_decode_) {
        if (!alloc_vram(d_hot_slots_all_, size_t(n_layers) * n_exp_cfg, vram_allocs_, err)) return false;
        for (int l = 0; l < n_layers; ++l) {
            const hipError_t cst = hipMemcpy(d_hot_slots_all_ + size_t(l) * n_exp_cfg,
                                             layers_[l].hot_slot.data(),
                                             size_t(n_exp_cfg) * sizeof(int32_t), hipMemcpyHostToDevice);
            if (cst != hipSuccess) {
                err = std::string("hipMemcpy(hot_slot table) failed: ") + hipGetErrorString(cst);
                return false;
            }
        }
    }

    // 4. Allocate 8060S scratch
    if (rt_.has_helper()) {
        const size_t inter_bytes = size_t(cfg.expert_used_count) * FFN * sizeof(float);
        hipSetDevice(rt_.helper().id);
        const hipError_t mst = hipMalloc(&h8060_inter_, inter_bytes);
        if (mst == hipSuccess) alloc_fill_memset(h8060_inter_, inter_bytes, "h8060");
        if (mst == hipSuccess) alloc_log(h8060_inter_, inter_bytes, "h8060_inter");
        hipSetDevice(rt_.primary().id);
        if (mst != hipSuccess) {
            err = std::string("hipMalloc(8060S inter, ") + std::to_string(inter_bytes) +
                  " bytes) failed: " + hipGetErrorString(mst);
            return false;
        }
    }

    // 5. Single coherent pinned SharedBuffer for zero-copy R9700 <-> 8060S <-> CPU exchange
    if (!shared_.alloc(64 * 1024, err)) return false;
    hipSetDevice(rt_.primary().id);
    if (const hipError_t gst = hipHostGetDevicePointer(&shared_dev0_, shared_.host_ptr, 0);
        gst != hipSuccess || !shared_dev0_) {
        err = std::string("hipHostGetDevicePointer(shared_dev0) failed: ") + hipGetErrorString(gst);
        return false;
    }
    if (rt_.has_helper()) {
        hipSetDevice(rt_.helper().id);
        const hipError_t gst = hipHostGetDevicePointer(&shared_dev1_, shared_.host_ptr, 0);
        hipSetDevice(rt_.primary().id);
        if (gst != hipSuccess || !shared_dev1_) {
            err = std::string("hipHostGetDevicePointer(shared_dev1) failed: ") + hipGetErrorString(gst);
            return false;
        }
    }
    uint8_t* sp = static_cast<uint8_t*>(shared_.host_ptr);
    auto take = [&](size_t bytes) -> void* {
        void* p = sp;
        sp += (bytes + 63) & ~size_t(63);
        return p;
    };
    s_x_fp16_        = static_cast<__half*>(take(H * sizeof(__half)));
    s_x_q8_1_        = static_cast<BlockQ8_1*>(take((H / 32) * sizeof(BlockQ8_1)));
    s_cold_out_      = static_cast<__half*>(take(H * sizeof(__half)));
    s_router_ids_    = static_cast<int32_t*>(take(16 * sizeof(int32_t)));
    s_router_w_      = static_cast<float*>(take(16 * sizeof(float)));
    s_router_history_ = static_cast<int32_t*>(take(size_t(n_layers) * 16 * sizeof(int32_t)));
    s_cold_ids_      = static_cast<int32_t*>(take(16 * sizeof(int32_t)));
    s_cold_w_        = static_cast<float*>(take(16 * sizeof(float)));
    s_hot_gate_ptrs_ = static_cast<const void**>(take(16 * sizeof(void*)));
    s_hot_up_ptrs_   = static_cast<const void**>(take(16 * sizeof(void*)));
    s_hot_down_ptrs_ = static_cast<const void**>(take(16 * sizeof(void*)));
    s_hot_w_         = static_cast<float*>(take(16 * sizeof(float)));
    s_ple_emb_host_  = static_cast<float*>(take(H * sizeof(float)));
    s_next_tok_      = static_cast<int32_t*>(take(sizeof(int32_t)));
    s_pos_           = static_cast<int32_t*>(take(sizeof(int32_t)));
    s_sync_flag_     = static_cast<uint32_t*>(take(sizeof(uint32_t)));
    *s_sync_flag_    = 0;
    helper_sync_seq_ = 0;

    s_m1_router_history_ = nullptr;
    s_m1_graph_phase_ = nullptr;
    if (exl3_) {
        if (!alloc_vram(exl3_input_, 6144, vram_allocs_, err) ||
            !alloc_vram(exl3_qk_, 12288, vram_allocs_, err) ||
            !alloc_vram(exl3_index_, 640, vram_allocs_, err) || !h8060_inter_) return false;
        exl3_hot_args_ = static_cast<Exl3Expert*>(take(16 * sizeof(Exl3Expert)));
        exl3_cold_args_ = static_cast<Exl3Expert*>(take(16 * sizeof(Exl3Expert)));
        exl3_cold_out_ = static_cast<float*>(take(H * sizeof(float)));
        const char* gpu_dispatch = std::getenv("UKA_M1_GPU_DISPATCH");
        const int k = cfg.expert_used_count;
        if (!gpu_dispatch || std::strcmp(gpu_dispatch, "0") != 0) {
            s_m1_cold_count_ = static_cast<int*>(take(sizeof(int)));
            s_m1_router_history_ = static_cast<int32_t*>(take(size_t(n_layers) * k * sizeof(int32_t)));
            s_m1_graph_phase_ = static_cast<uint32_t*>(take(sizeof(uint32_t)));
            *s_m1_graph_phase_ = 0;
            if (!alloc_vram(d_m1_hot_, k, vram_allocs_, err) ||
                !alloc_vram(d_m1_hot_w_, k, vram_allocs_, err) ||
                !alloc_vram(d_m1_hot_count_, 2, vram_allocs_, err)) return false;
            for (auto& lw : layers_) {
                if (!alloc_vram(lw.m1_experts, n_exp_cfg, vram_allocs_, err) ||
                    !alloc_vram(lw.m1_hot_slot, n_exp_cfg, vram_allocs_, err) ||
                    !exl3_status(hipMemcpy(lw.m1_experts, lw.exl3_experts.data(),
                        size_t(n_exp_cfg) * sizeof(Exl3Expert), hipMemcpyHostToDevice), err) ||
                    !exl3_status(hipMemcpy(lw.m1_hot_slot, lw.hot_slot.data(),
                        size_t(n_exp_cfg) * sizeof(int32_t), hipMemcpyHostToDevice), err)) return false;
            }
        }
        int slots = std::accumulate(layer_n_hot.begin(), layer_n_hot.end(), 0);
        std::fprintf(stderr, "[uka] EXL3 hot experts %d/%d (%.2f%%)\n", slots,
                     n_layers*n_exp_cfg, 100.0*slots/(n_layers*n_exp_cfg));
    }
    lt.mark("scratch_alloc");
    kernels::set_uka_q8_x_scratch(d_x_q8_, d_x_d_);
    if (exl3_) {
        // Grow the shared MoE/partial scratch to its worst case BEFORE graph
        // capture: a realloc during/after capture would leave captured kernel
        // args pointing at freed or graph-pool memory.
        const size_t pairs_max = size_t(kMaxVerifyT) * cfg.expert_used_count;
        const size_t reserve = std::max(
            2 * size_t(32) * pairs_max * size_t(FFN),   // grouped gate/up
            size_t(32) * pairs_max * size_t(H));         // grouped down
        exl3_moe_reserve(reserve);
        if (rt_.has_helper()) {
            hipSetDevice(rt_.helper().id);
            exl3_moe_reserve(reserve);
            hipSetDevice(rt_.primary().id);
        }
    }
    // Pre-reserve the fused LM-head partial workspace BEFORE HIP graph
    // capture so no hipMalloc can run inside a capture (the pointer is baked
    // into captured kernel args).
    lmhead_ws_ready_ = kernels::reserve_lmhead_argmax_ws(
        static_cast<int>(tok_.vocab_size()), kMaxVerifyT);
    // Single-Sequence Checkpoint Cache RAM budgets (0 MiB disables checkpoint saves)
    {
        size_t ckpt_mb = CheckpointStore::kDefaultMaxBytes >> 20;
        size_t ckpt_slots = CheckpointStore::kDefaultMaxSlots;
        if (const char* e = std::getenv("UKA_CKPT_MAX_MB")) {
            const long v = std::atol(e);
            ckpt_mb = (v > 0) ? static_cast<size_t>(v) : 0;
        }
        if (const char* e = std::getenv("UKA_CKPT_MAX_SLOTS")) {
            const long v = std::atol(e);
            if (v > 0) ckpt_slots = static_cast<size_t>(v);
        }
        ckpt_store_.set_max_bytes(ckpt_mb << 20);
        ckpt_store_.set_max_slots(ckpt_slots);
    }
    lt.mark("reserve");
    reset_state();
    lt.mark("reset_state");
    build_graphs();
    lt.mark("build_graphs");
    if (direct_load_) {
        // Direct reads bypass the page cache; drop the few stray buffered
        // pages (un-aligned head/tail, headers) so they don't linger.
        for (const auto& sh : model_.shards()) file_evict(sh.path);
        if (exl3_) {
            std::error_code ec;
            for (const auto& e : std::filesystem::directory_iterator(exl3_dir_, ec))
                file_evict(e.path().string());
        }
        lt.mark("post_evict");
    }
    if (load_hash_) {
        hipSetDevice(rt_.primary().id);
        hipDeviceSynchronize();
        hash_loaded_weights();
    }
    std::fprintf(stderr, "[uka] Model ready (HIP Graphs: %s).\n", graphs_ready_ ? "ON" : "OFF");
    return true;
}

static bool gdn_decode_fuse_io() {
    return env_flag_default_on(std::getenv("UKA_GDN_DECODE_FUSE_IO"));
}

void UkaEngine::record_attention_input(int l, hipStream_t ps, float* residual,
                                       const float* ple, float* history, float* precomputed_key,
                                       const float* precomputed_value, bool ple_only) {
    const auto& cfg = model_.config();
    const auto& lw = layers_[l];
    const int H = static_cast<int>(cfg.embedding_length);
    const int hc = static_cast<int>(cfg.hc_count);
    const int hc_dim = H * hc;
    const int hc_lr = static_cast<int>(cfg.hc_low_rank);
    const float eps = cfg.rms_eps;
    if (lw.has_ple) {
        if (!precomputed_key) {
            project(lw.ple_key,   ple, d_ple_key_, hc_dim, H, ps);
            project(lw.ple_value, ple, d_ple_val_, H,      H, ps);
        }
        auto* key = precomputed_key ? precomputed_key : d_ple_key_;
        const auto* value = precomputed_value ? precomputed_value : d_ple_val_;
        kernels::launch_rms_norm_grouped(key, static_cast<const float*>(lw.ple_norm_key.ptr),   key, H, hc, hc, eps, ps);
        kernels::launch_rms_norm_grouped(residual,       static_cast<const float*>(lw.ple_norm_query.ptr), d_ple_qry_, H, hc, hc, eps, ps);
        kernels::launch_ple_gate(key, d_ple_qry_, d_ple_g_, H, hc, ps);
        kernels::launch_ple_mul_gate(value, d_ple_g_, d_ple_gated_, H, hc, ps);
        kernels::launch_rms_norm_grouped(d_ple_gated_, static_cast<const float*>(lw.ple_norm_conv.ptr), d_ple_norm_, H, hc, hc, eps, ps);
        kernels::launch_ple_dilated_conv_residual(residual, d_ple_gated_, d_ple_norm_, history,
                                                  static_cast<const float*>(lw.ple_conv1d.ptr), hc_dim, ps);
        kernels::launch_ple_history_advance(history, d_ple_norm_, hc_dim, ps);
    }

    if (ple_only) return;

    // Half 1: Fused HC read (16B-aligned UKA_Q8 + fused hc_inject!) -> GDN or QSA -> HC write
    kernels::launch_rms_norm_grouped(residual, static_cast<const float*>(lw.hc_attn_norm.ptr), d_xn_, H, hc, hc, eps, ps);
    if (lw.hc_attn_down.type == TensorType::UKA_Q8 && lw.hc_attn_up.type == TensorType::UKA_Q8 &&
        lw.hc_attn_inject.type == TensorType::F32) {
        kernels::launch_hc_down_silu_inject_uka_q8(lw.hc_attn_down.ptr,
                                                   static_cast<const float*>(lw.hc_attn_inject.ptr),
                                                   d_xn_, d_lo_, d_inject_, hc_lr, hc_dim, hc, ps);
        kernels::launch_hc_up_pre_gated_uka_q8(lw.hc_attn_up.ptr, d_lo_, d_xn_, d_mixed_, H, hc, hc_lr, ps);
    } else if (lw.hc_attn_down.type == TensorType::Q8_0 && lw.hc_attn_up.type == TensorType::Q8_0 &&
               lw.hc_attn_inject.type == TensorType::F32) {
        kernels::launch_hc_down_silu_inject_q8_0(lw.hc_attn_down.ptr,
                                                 static_cast<const float*>(lw.hc_attn_inject.ptr),
                                                 d_xn_, d_lo_, d_inject_, hc_lr, hc_dim, hc, ps);
        kernels::launch_hc_up_pre_gated_q8_0(lw.hc_attn_up.ptr, d_lo_, d_xn_, d_mixed_, H, hc, hc_lr, ps);
    } else {
        project(lw.hc_attn_down, d_xn_, d_lo_,      hc_lr,  hc_dim, ps);
        kernels::launch_gr_down_silu(d_lo_, hc_lr, hc, ps);
        project(lw.hc_attn_up,   d_lo_, d_gate_hc_, hc_dim, hc_lr,  ps);
        kernels::launch_gr_pre_gated(d_xn_, d_gate_hc_, d_mixed_, H, hc, ps);
        project(lw.hc_attn_inject, d_xn_, d_inject_, hc, hc_dim, ps);
    }
}

void UkaEngine::record_layer_pre(int l, hipStream_t ps, bool sparse, bool fused_m1,
                                 const SessionSlot* slot, const int32_t* batch_pos,
                                 float* residual, const float* ple, const AttentionInputs* inputs,
                                 bool device_route) {
    if (!residual) residual = d_R_;
    if (!inputs) record_attention_input(l, ps, residual, ple ? ple : d_ple_emb_,
                                           slot ? slot->ple_history : ple_hist_dev_);
    record_attention(l, ps, sparse, fused_m1, slot, slot ? batch_pos : dev0_ptr(s_pos_),
                     inputs, false);
    const auto& cfg = model_.config();
    kernels::launch_gr_write(residual, d_block_out_, inputs ? inputs->inject : d_inject_,
                             cfg.embedding_length, cfg.hc_count, ps);
    record_ffn_input(l, ps, residual, fused_m1, device_route);
}

void UkaEngine::record_attention(int l, hipStream_t ps, bool sparse, bool fused_m1,
                                 const SessionSlot* slot, const int32_t* position,
                                 const AttentionInputs* inputs, bool defer_projection) {
    const auto& cfg = model_.config();
    const auto& lw = layers_[l];
    const int H = static_cast<int>(cfg.embedding_length);
    const float eps = cfg.rms_eps;
    const auto* state = slot ? &slot->layers[l] : nullptr;
    const auto* mixed = inputs ? inputs->mixed : d_mixed_;
    if (lw.is_qsa) {
        auto* query = inputs ? inputs->query : d_q_full_;
        auto* key = inputs ? inputs->key : d_k_raw_;
        auto* value = inputs ? inputs->value : d_v_raw_;
        const int n_head = static_cast<int>(cfg.head_count);
        const int n_kv   = static_cast<int>(cfg.head_count_kv);
        const int hd     = static_cast<int>(cfg.key_length);
        if (!inputs) {
            if (lw.attn_q.type == TensorType::UKA_Q8 && lw.attn_k.type == TensorType::UKA_Q8 && lw.attn_v.type == TensorType::UKA_Q8) {
                kernels::launch_gemv_uka_q8_triple(lw.attn_q.ptr, query, n_head * 2 * hd,
                                                   lw.attn_k.ptr, key,  n_kv * hd,
                                                   lw.attn_v.ptr, value,  n_kv * hd, mixed, H, ps);
            } else if (lw.attn_q.type == TensorType::Q8_0 && lw.attn_k.type == TensorType::Q8_0 && lw.attn_v.type == TensorType::Q8_0) {
                kernels::launch_gemv_q8_0_triple(lw.attn_q.ptr, query, n_head * 2 * hd,
                                                 lw.attn_k.ptr, key,  n_kv * hd,
                                                 lw.attn_v.ptr, value,  n_kv * hd, mixed, H, ps);
            } else {
                project(lw.attn_k, mixed, key, n_kv * hd, H, ps);
                project(lw.attn_v, mixed, value, n_kv * hd, H, ps);
                project(lw.attn_q, mixed, query, n_head * 2 * hd, H, ps);
            }
        }
        if (kv_int8_) {
            auto* index = slot ? state->index : idx_k_cache_[l];
            kernels::launch_qsa_k_norm_rope_append_q8(key, value, static_cast<const float*>(lw.attn_k_norm.ptr),
                                                      (slot ? state->key : k_cache_q8_[l]), (slot ? state->key_scale : k_scale_q8_[l]), (slot ? state->value : v_cache_q8_[l]), (slot ? state->value_scale : v_scale_q8_[l]),
                                                      n_kv, hd, static_cast<int>(cfg.rope_dim),
                                                      position, max_seq_, cfg.rope_freq_base, eps, ps);
            kernels::launch_qsa_q_norm_rope(query, static_cast<const float*>(lw.attn_q_norm.ptr), d_q_fp16_,
                                            n_head, hd, static_cast<int>(cfg.rope_dim), position, cfg.rope_freq_base, eps, ps);
            int active_tiles = 0;
            int dynamic_top_k = -1;
            if (decode_index_enabled_ && lw.has_indexer && index) {
                if (exl3_) project(lw.idx_q_proj, mixed, exl3_index_, 640, H, ps);
                else project(lw.idx_k_proj, mixed, d_idx_raw_, 128, H, ps);
                kernels::launch_qsa_decode_pool_key(exl3_ ? exl3_index_ + 512 : d_idx_raw_, static_cast<const float*>(lw.idx_k_norm.ptr),
                    index, position, cfg.rope_dim, cfg.rope_freq_base, eps, ps);
                if (sparse) {
                    if (!exl3_) project(lw.idx_q_proj, mixed, d_idx_raw_, 4 * 128, H, ps);
                    const auto* pos_ptr = fused_m1 ? position : nullptr;
                    kernels::launch_qsa_idx_q_norm_rope_batch(exl3_ ? exl3_index_ : d_idx_raw_, static_cast<const float*>(lw.idx_q_norm.ptr),
                        d_idx_query_, 1, 4, 128, cfg.rope_dim, cur_pos_, cfg.rope_freq_base, eps, ps, pos_ptr);
                    const int tiles = (fused_m1 ? max_seq_ - 1 : cur_pos_) / 32 + 1;
                    const int top_k = std::min(64, int(cfg.indexer_top_k / 32));
                    kernels::launch_qsa_decode_select(d_idx_query_, index, d_idx_scores_, d_idx_tiles_,
                                                      tiles, top_k, ps, pos_ptr);
                    active_tiles = std::min(tiles, 40 + top_k);
                    if (fused_m1) dynamic_top_k = top_k;
                }
            }
            kernels::launch_qsa_decode_attn_gated_q8(d_q_fp16_, query,
                                                     (slot ? state->key : k_cache_q8_[l]), (slot ? state->key_scale : k_scale_q8_[l]), (slot ? state->value : v_cache_q8_[l]), (slot ? state->value_scale : v_scale_q8_[l]),
                                                     d_qsa_part_o_, d_qsa_part_m_, d_qsa_part_l_, d_attn_out_,
                                                     n_head, n_kv, hd, position, max_seq_, 1.0f / std::sqrt(float(hd)), ps,
                                                     active_tiles ? d_idx_tiles_ : nullptr, active_tiles, dynamic_top_k);
        } else {
            kernels::launch_qsa_k_norm_rope_append(key, value, static_cast<const float*>(lw.attn_k_norm.ptr),
                                                   k_cache_[l], v_cache_[l], n_kv, hd, static_cast<int>(cfg.rope_dim),
                                                   position, max_seq_, cfg.rope_freq_base, eps, ps);
            kernels::launch_qsa_q_norm_rope(query, static_cast<const float*>(lw.attn_q_norm.ptr), d_q_fp16_,
                                            n_head, hd, static_cast<int>(cfg.rope_dim), position, cfg.rope_freq_base, eps, ps);
            kernels::launch_qsa_decode_attn_gated(d_q_fp16_, query, k_cache_[l], v_cache_[l],
                                                  d_qsa_part_o_, d_qsa_part_m_, d_qsa_part_l_, d_attn_out_,
                                                  n_head, n_kv, hd, position, max_seq_, 1.0f / std::sqrt(float(hd)), ps);
        }
        if (!defer_projection) project(lw.attn_output, d_attn_out_, d_block_out_, H, n_head * hd, ps);
    } else {
        auto* qkv = inputs ? inputs->query : d_qkv_;
        auto* gate = inputs ? inputs->key : d_z_;
        auto* conv = slot ? state->gdn_conv : gdn_conv_base(l);
        auto* recurrent = slot ? state->gdn_state : gdn_state_base(l);
        const int S   = static_cast<int>(cfg.ssm_state_size);
        const int h_k = static_cast<int>(cfg.ssm_group_count);
        const int h_v = static_cast<int>(cfg.ssm_time_step_rank);
        const int V   = static_cast<int>(cfg.ssm_inner_size);
        const int qk  = S * h_k;
        if (!inputs) {
            if (lw.attn_qkv.type == TensorType::UKA_Q8 && lw.attn_gate.type == TensorType::UKA_Q8) {
                kernels::launch_gemv_uka_q8_pair(lw.attn_qkv.ptr, qkv, gdn_width_,
                                                 lw.attn_gate.ptr, gate, V, mixed, H, ps);
            } else if (lw.attn_qkv.type == TensorType::Q8_0 && lw.attn_gate.type == TensorType::Q8_0) {
                kernels::launch_gemv_q8_0_pair(lw.attn_qkv.ptr, qkv, gdn_width_,
                                               lw.attn_gate.ptr, gate, V, mixed, H, ps);
            } else {
                project(lw.attn_qkv,  mixed, qkv, gdn_width_, H, ps);
                project(lw.attn_gate, mixed, gate,   V,     H, ps);
            }
        }
        // The verify kernels also support a single token. Keep this experimental
        // decode path opt-in; the original launches remain the default.
        const char* fuse_env = std::getenv("UKA_GDN_DECODE_FUSE");
        if (fuse_env && std::strcmp(fuse_env, "1") == 0 && S == 128 &&
            h_k > 0 && h_v % h_k == 0 && gdn_width_ == (2 * h_k + h_v) * S) {
            kernels::launch_gdn_verify_prep(
                conv, conv, qkv, static_cast<const float*>(lw.ssm_conv1d.ptr),
                nullptr, d_h_, nullptr, nullptr, nullptr,
                static_cast<const float*>(lw.ssm_alpha.ptr), static_cast<const float*>(lw.ssm_beta.ptr),
                mixed, H, static_cast<const float*>(lw.ssm_dt_bias.ptr), static_cast<const float*>(lw.ssm_a.ptr),
                d_gdn_gate_, d_beta_, d_gdn_decode_ctr_, 1, gdn_width_, h_k, h_v, eps, true, ps);
            const bool expand_qk = exl3_ && !gdn_decode_fuse_io();
            if (expand_qk) launch_exl3_expand_qk(d_h_, exl3_qk_, h_k, h_v, S, ps);
            kernels::launch_gdn_verify_step_norm(
                recurrent, recurrent, expand_qk ? exl3_qk_ : d_h_,
                expand_qk ? exl3_qk_ + V : d_h_ + qk, d_h_ + 2 * qk,
                gdn_width_, expand_qk ? h_v : h_k, d_gdn_gate_, d_beta_, gate,
                static_cast<const float*>(lw.ssm_norm.ptr), d_y_, d_gdn_decode_ctr_,
                1, h_v, S, eps, ps, exl3_ && !expand_qk ? h_v / h_k : 0);
        } else {
            kernels::launch_gdn_conv_silu_l2(conv, conv, qkv, static_cast<const float*>(lw.ssm_conv1d.ptr),
                                             d_h_, gdn_width_, h_k, S, eps, ps);
            if (lw.ssm_alpha.type == TensorType::F32 && lw.ssm_beta.type == TensorType::F32) {
                kernels::launch_gdn_fused_ab_gate(static_cast<const float*>(lw.ssm_alpha.ptr),
                                                  static_cast<const float*>(lw.ssm_beta.ptr),
                                                  static_cast<const float*>(lw.ssm_dt_bias.ptr),
                                                  static_cast<const float*>(lw.ssm_a.ptr),
                                                  mixed, d_beta_, d_gdn_gate_, h_v, H, ps);
            } else {
                project(lw.ssm_alpha, mixed, d_alpha_, h_v, H, ps);
                project(lw.ssm_beta,  mixed, d_beta_,  h_v, H, ps);
                kernels::launch_gdn_chunk_alpha_beta_gate(d_alpha_, static_cast<const float*>(lw.ssm_dt_bias.ptr),
                                                          static_cast<const float*>(lw.ssm_a.ptr), d_beta_, d_gdn_gate_, 1, h_v, ps);
            }
            if (exl3_) launch_exl3_expand_qk(d_h_, exl3_qk_, h_k, h_v, S, ps);
            kernels::launch_gdn_step_out_norm(recurrent, recurrent, exl3_ ? exl3_qk_ : d_h_,
                                              exl3_ ? exl3_qk_ + V : d_h_ + qk, d_h_ + 2 * qk,
                                              d_gdn_gate_, d_beta_, gate, static_cast<const float*>(lw.ssm_norm.ptr),
                                              d_y_, exl3_ ? h_v : h_k, h_v, S, eps, ps);
        }
        if (!defer_projection) project(lw.ssm_out, d_y_, d_block_out_, H, V, ps);
    }

}

void UkaEngine::record_ffn_input(int l, hipStream_t ps, float* residual, bool fused_m1, bool device_route) {
    const auto& cfg = model_.config();
    const auto& lw = layers_[l];
    const int H = static_cast<int>(cfg.embedding_length);
    const int hc = static_cast<int>(cfg.hc_count);
    const int hc_dim = H * hc;
    const int hc_lr = static_cast<int>(cfg.hc_low_rank);
    const float eps = cfg.rms_eps;

    // Half 2 pre-MoE: Fused HC read (including hc_ffn_inject!) + Router Top-10 + Q8_1 activation publish
    kernels::launch_rms_norm_grouped(residual, static_cast<const float*>(lw.hc_ffn_norm.ptr), d_xn_, H, hc, hc, eps, ps);
    const bool fuse_activation = fused_m1;
    bool published_fp16 = false;
    if (lw.hc_ffn_down.type == TensorType::UKA_Q8 && lw.hc_ffn_up.type == TensorType::UKA_Q8 &&
        lw.hc_ffn_inject.type == TensorType::F32) {
        kernels::launch_hc_down_silu_inject_uka_q8(lw.hc_ffn_down.ptr,
                                                   static_cast<const float*>(lw.hc_ffn_inject.ptr),
                                                   d_xn_, d_lo_, d_inject_, hc_lr, hc_dim, hc, ps);
        kernels::launch_hc_up_pre_gated_uka_q8(lw.hc_ffn_up.ptr, d_lo_, d_xn_, d_mixed_, H, hc, hc_lr, ps);
    } else if (lw.hc_ffn_down.type == TensorType::Q8_0 && lw.hc_ffn_up.type == TensorType::Q8_0 &&
               lw.hc_ffn_inject.type == TensorType::F32) {
        kernels::launch_hc_down_silu_inject_q8_0(lw.hc_ffn_down.ptr,
                                                 static_cast<const float*>(lw.hc_ffn_inject.ptr),
                                                 d_xn_, d_lo_, d_inject_, hc_lr, hc_dim, hc, ps);
        kernels::launch_hc_up_pre_gated_q8_0(lw.hc_ffn_up.ptr, d_lo_, d_xn_, d_mixed_, H, hc, hc_lr, ps);
    } else {
        project(lw.hc_ffn_down, d_xn_, d_lo_,      hc_lr,  hc_dim, ps);
        kernels::launch_gr_down_silu(d_lo_, hc_lr, hc, ps);
        project(lw.hc_ffn_up,   d_lo_, d_gate_hc_, hc_dim, hc_lr,  ps);
        kernels::launch_gr_pre_gated(d_xn_, d_gate_hc_, d_mixed_, H, hc, ps,
            fuse_activation ? d_x_fp16_ : nullptr, fuse_activation && lw.m1_has_cold ? dev0_ptr(s_x_fp16_) : nullptr);
        published_fp16 = fuse_activation;
        project(lw.hc_ffn_inject, d_xn_, d_inject_, hc, hc_dim, ps);
    }

    record_router(l, ps, fused_m1, published_fp16, nullptr, device_route);
}

void UkaEngine::record_router(int l, hipStream_t ps, bool fused_m1, bool published_fp16,
                              const float* logits, bool device_route) {
    const auto& cfg = model_.config();
    const auto& lw = layers_[l];
    const int H = static_cast<int>(cfg.embedding_length);
    const int k_used = static_cast<int>(cfg.expert_used_count);
    if (!logits) {
        project(lw.ffn_gate_inp, d_mixed_, d_router_logits_, static_cast<int>(cfg.expert_count), H, ps);
        logits = d_router_logits_;
    }
    if (device_route && !exl3_) {
        kernels::launch_router_top10(logits, d_router_ids_, d_router_w_,
                                     static_cast<int>(cfg.expert_count), k_used, ps);
        // Preserve exact expert-activation accounting without making decode wait for
        // router results. The tiny D2H copy is fully asynchronous on the same stream.
        hipMemcpyAsync(s_router_history_ + size_t(l) * 16, d_router_ids_, size_t(k_used) * sizeof(int32_t),
                       hipMemcpyDeviceToHost, ps);
    } else {
        kernels::launch_router_top10(logits, dev0_ptr(s_router_ids_), dev0_ptr(s_router_w_),
                                     static_cast<int>(cfg.expert_count), k_used, ps);
    }
    if (exl3_) {
        if (!published_fp16) {
            kernels::launch_f32_to_fp16(d_mixed_, d_x_fp16_, H, ps);
            if (!fused_m1 || lw.m1_has_cold) {
                hipMemcpyAsync(s_x_fp16_, d_x_fp16_, H * sizeof(__half), hipMemcpyDeviceToHost, ps);
            }
        }
        return;
    }
    kernels::launch_quantize_q8_1(d_mixed_, d_x_q8_1_, H, ps);
    if (!device_route) {
        hipMemcpyAsync(s_x_q8_1_, d_x_q8_1_, size_t(H / 32) * sizeof(BlockQ8_1), hipMemcpyDeviceToHost, ps);
    }
    if (lw.exp_gate_type != TensorType::Q4_K || lw.exp_up_type != TensorType::Q4_K) {
        kernels::launch_f32_to_fp16(d_mixed_, d_x_fp16_, H, ps);
        if (!device_route) hipMemcpyAsync(s_x_fp16_, d_x_fp16_, H * sizeof(__half), hipMemcpyDeviceToHost, ps);
    }
}

void UkaEngine::record_layer_shared(int l, hipStream_t ps, bool reuse_m1_input) {
    const auto& cfg = model_.config();
    const auto& lw = layers_[l];
    const int H = static_cast<int>(cfg.embedding_length);
    const int FFN = static_cast<int>(cfg.expert_ffn_length);

    if (lw.ffn_gate_shexp.type == TensorType::UKA_Q8 && lw.ffn_up_shexp.type == TensorType::UKA_Q8) {
        kernels::launch_shared_gate_up_swiglu_uka_q8(lw.ffn_gate_shexp.ptr, lw.ffn_up_shexp.ptr,
                                                     d_mixed_, d_sh_gate_, FFN, H, ps);
    } else if (lw.ffn_gate_shexp.type == TensorType::Q8_0 && lw.ffn_up_shexp.type == TensorType::Q8_0) {
        kernels::launch_shared_gate_up_swiglu_q8_1(lw.ffn_gate_shexp.ptr, lw.ffn_up_shexp.ptr,
                                                   d_x_q8_1_, d_sh_gate_, FFN, H, ps);
    } else {
        if (exl3_ && lw.ffn_gate_shexp.matrix.valid() && lw.ffn_up_shexp.matrix.valid()) {
            // Single fp16 conversion + one fused pair launch instead of two
            // conversions and two independent project() launches.
            if (!reuse_m1_input) kernels::launch_f32_to_fp16(d_mixed_, exl3_input_, H, ps);
            auto input = reinterpret_cast<_Float16*>(reuse_m1_input ? d_x_fp16_ : exl3_input_);
            launch_exl3_gemv_f16_pair(lw.ffn_gate_shexp.matrix, lw.ffn_up_shexp.matrix,
                                      input, d_sh_gate_, d_sh_up_,
                                      reinterpret_cast<_Float16*>(exl3_input_), 1, ps);
        } else {
            project(lw.ffn_gate_shexp, d_mixed_, d_sh_gate_, FFN, H, ps);
            project(lw.ffn_up_shexp,   d_mixed_, d_sh_up_,   FFN, H, ps);
        }
        kernels::launch_swiglu(d_sh_gate_, d_sh_up_, d_sh_gate_, FFN, ps);
    }
    project(lw.ffn_down_shexp, d_sh_gate_, d_sh_out_, H, FFN, ps);
    kernels::launch_shared_gate_scale(d_mixed_, static_cast<const float*>(lw.ffn_gate_inp_shexp.ptr), d_sh_out_, H, ps);
}

void UkaEngine::record_final_hc(hipStream_t ps, const float* residual) {
    const auto& cfg = model_.config();
    const int H = static_cast<int>(cfg.embedding_length);
    const int hc = static_cast<int>(cfg.hc_count);
    const int hc_dim = H * hc;
    const int hc_lr = static_cast<int>(cfg.hc_low_rank);
    const float eps = cfg.rms_eps;

    kernels::launch_rms_norm_grouped(residual ? residual : d_R_, static_cast<const float*>(w_out_hc_norm_.ptr), d_xn_, H, hc, hc, eps, ps);
    if (w_out_hc_down_.type == TensorType::UKA_Q8 && w_out_hc_up_.type == TensorType::UKA_Q8) {
        kernels::launch_hc_down_silu_uka_q8(w_out_hc_down_.ptr, d_xn_, d_lo_, hc_lr, hc_dim, hc, ps);
        kernels::launch_hc_up_pre_gated_uka_q8(w_out_hc_up_.ptr, d_lo_, d_xn_, d_mixed_, H, hc, hc_lr, ps);
    } else if (w_out_hc_down_.type == TensorType::Q8_0 && w_out_hc_up_.type == TensorType::Q8_0) {
        kernels::launch_hc_down_silu_q8_0(w_out_hc_down_.ptr, d_xn_, d_lo_, hc_lr, hc_dim, hc, ps);
        kernels::launch_hc_up_pre_gated_q8_0(w_out_hc_up_.ptr, d_lo_, d_xn_, d_mixed_, H, hc, hc_lr, ps);
    } else {
        project(w_out_hc_down_, d_xn_, d_lo_,      hc_lr,  hc_dim, ps);
        kernels::launch_gr_down_silu(d_lo_, hc_lr, hc, ps);
        project(w_out_hc_up_,   d_lo_, d_gate_hc_, hc_dim, hc_lr,  ps);
        kernels::launch_gr_pre_gated(d_xn_, d_gate_hc_, d_mixed_, H, hc, ps);
    }

}

void UkaEngine::record_lm_head(hipStream_t ps) {
    record_final_hc(ps);
    const int H = static_cast<int>(model_.config().embedding_length);
    if (lmhead_decode_fused()) {
        const uint32_t* hist = (sampling_.repeat_penalty > 1.0f) ? d_tok_hist_ : nullptr;
        if (exl3_) {
            kernels::launch_f32_to_fp16(d_mixed_, exl3_input_, H, ps);
            const hipError_t st = launch_exl3_lmhead_argmax(
                w_output_.matrix, reinterpret_cast<const _Float16*>(exl3_input_), 1,
                d_ban_mask_, ban_penalty_, hist, sampling_.repeat_penalty,
                dev0_ptr(s_next_tok_), ps);
            if (st == hipSuccess) { lm_head_record_fused_ = true; return; }
        } else if (kernels::launch_lmhead_argmax(
                       w_output_.type, w_output_.ptr, d_mixed_, 1,
                       static_cast<int>(tok_.vocab_size()), H,
                       d_ban_mask_, ban_penalty_, hist, sampling_.repeat_penalty,
                       dev0_ptr(s_next_tok_), ps)) {
            lm_head_record_fused_ = true;
            return;
        }
    }
    project(w_output_, d_mixed_, d_logits_, static_cast<int>(tok_.vocab_size()), H, ps);
    kernels::launch_argmax_f32(d_logits_, static_cast<int>(tok_.vocab_size()), dev0_ptr(s_next_tok_), ps, d_ban_mask_, ban_penalty_);
    lm_head_record_fused_ = false;
}

void UkaEngine::destroy_m1_decode_graph_slot(int parity) {
    m1_decode_capture_attempted_[parity] = false;
    m1_decode_graph_dflash_[parity] = false;
    if (m1_primary_decode_graph_[parity]) {
        hipGraphExecDestroy(m1_primary_decode_graph_[parity]);
        m1_primary_decode_graph_[parity] = nullptr;
    }
    for (auto event : m1_primary_publish_[parity]) if (event) hipEventDestroy(event);
    m1_primary_publish_[parity].clear();
    if (m1_helper_decode_graph_[parity] || !m1_helper_publish_[parity].empty()) {
        hipSetDevice(rt_.helper().id);
        if (m1_helper_decode_graph_[parity]) hipGraphExecDestroy(m1_helper_decode_graph_[parity]);
        m1_helper_decode_graph_[parity] = nullptr;
        for (auto event : m1_helper_publish_[parity]) if (event) hipEventDestroy(event);
        m1_helper_publish_[parity].clear();
        hipSetDevice(rt_.primary().id);
    }
}

void UkaEngine::destroy_m1_decode_graphs() {
    destroy_m1_decode_graph_slot(0);
    destroy_m1_decode_graph_slot(1);
}

hipError_t UkaEngine::record_m1_decode_helper(int parity) {
    const auto hs = rt_.helper_stream();
    auto* phase = dev1_ptr(s_m1_graph_phase_);
    for (size_t l = 0; l < layers_.size(); ++l) {
        if (!layers_[l].m1_has_cold) continue;
        const uint32_t ready = 2 * l + 1;
        auto st = hipStreamWaitValue32(hs, phase, ready, hipStreamWaitValueEq);
        if (st == hipSuccess) st = record_exl3_m1_experts(true);
        if (st == hipSuccess) st = hipEventRecordWithFlags(m1_helper_publish_[parity][l], hs, hipEventRecordExternal);
        if (st == hipSuccess) st = hipStreamWriteValue32(hs, phase, ready + 1, 0);
        if (st != hipSuccess) return st;
    }
    return hipSuccess;
}

void UkaEngine::build_m1_decode_graphs(bool sparse) {
    const int parity = gdn_parity_ ? 1 : 0;
    destroy_m1_decode_graph_slot(parity);
    // Capture each device independently. Each cold layer has two distinct
    // phases: its route and input are ready, then its helper output is ready.
    // A phase cannot repeat before both graphs complete a token.
    auto capture = [](hipStream_t stream, hipGraphExec_t& exec, auto record) {
        auto st = hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed);
        if (st != hipSuccess) return st;
        st = record();
        hipGraph_t graph = nullptr;
        const auto ended = hipStreamEndCapture(stream, &graph);
        if (st == hipSuccess) st = ended;
        if (st == hipSuccess) st = hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
        if (graph) hipGraphDestroy(graph);
        if (st == hipSuccess) upload_graph_exec(exec, stream);
        return st;
    };
    auto create_publish_events = [&](std::vector<hipEvent_t>& events) {
        events.resize(layers_.size());
        for (size_t l = 0; l < layers_.size(); ++l) {
            if (!layers_[l].m1_has_cold) continue;
            const auto st = hipEventCreateWithFlags(&events[l], hipEventDisableTiming | hipEventReleaseToSystem);
            if (st != hipSuccess) return st;
        }
        return hipSuccess;
    };
    const auto ps = rt_.primary_stream();
    auto st = create_publish_events(m1_primary_publish_[parity]);
    if (st == hipSuccess) st = capture(ps, m1_primary_decode_graph_[parity], [&] {
        auto* phase = dev0_ptr(s_m1_graph_phase_);
        for (int l = 0; l < static_cast<int>(layers_.size()); ++l) {
            const bool cold = layers_[l].m1_has_cold;
            const uint32_t ready = 2 * l + 1;
            record_layer_pre(l, ps, sparse, /*fused_m1=*/true);
            auto step = record_m1_route(l);
            if (step == hipSuccess && cold) {
                step = hipEventRecordWithFlags(m1_primary_publish_[parity][l], ps, hipEventRecordExternal);
            }
            if (step == hipSuccess && cold) step = hipStreamWriteValue32(ps, phase, ready, 0);
            if (step != hipSuccess) return step;
            record_layer_shared(l, ps, /*reuse_m1_input=*/true);
            step = record_exl3_m1_experts(false);
            if (step == hipSuccess && cold) step = hipStreamWaitValue32(ps, phase, ready + 1, hipStreamWaitValueEq);
            if (step != hipSuccess) return step;
            record_m1_combine();
            record_dflash_hidden_tap(l, ps);
        }
        record_lm_head(ps);
        return hipGetLastError();
    });
    if (st == hipSuccess && std::any_of(layers_.begin(), layers_.end(),
                                      [](const auto& lw) { return lw.m1_has_cold; })) {
        hipSetDevice(rt_.helper().id);
        st = create_publish_events(m1_helper_publish_[parity]);
        if (st == hipSuccess) {
            st = capture(rt_.helper_stream(), m1_helper_decode_graph_[parity],
                         [this, parity] { return record_m1_decode_helper(parity); });
        }
        hipSetDevice(rt_.primary().id);
    }
    if (st != hipSuccess) {
        std::fprintf(stderr, "[uka] EXL3 M=1 decode graph capture failed: %s\n", hipGetErrorString(st));
        destroy_m1_decode_graph_slot(parity);
    } else {
        std::fprintf(stderr, "[uka] EXL3 M=1 decode graphs enabled (%d launches/token)\n",
                     m1_helper_decode_graph_[parity] ? 2 : 1);
    }
    m1_decode_capture_attempted_[parity] = true;
    m1_decode_graph_sparse_[parity] = sparse;
    m1_decode_graph_dflash_[parity] = d_dflash_cap_ != nullptr;
}

void UkaEngine::build_graphs() {
    destroy_graphs();
    hipSetDevice(rt_.primary().id);
    hipEventCreateWithFlags(&ev_primary_, hipEventDisableTiming);
    if (rt_.has_helper()) {
        hipSetDevice(rt_.helper().id);
        hipEventCreateWithFlags(&ev_helper_, hipEventDisableTiming);
        hipSetDevice(rt_.primary().id);
    }
    if (std::getenv("UKA_NO_GRAPH") != nullptr) return;
    hipStream_t ps = rt_.primary_stream();
    if (s_m1_router_history_) {
        // The expert grids use the same buffers and capacity in every layer.
        auto capture_m1 = [this](hipStream_t stream, bool cold, hipGraphExec_t& exec) {
            if (hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal) != hipSuccess) return;
            const auto launched = record_exl3_m1_experts(cold);
            hipGraph_t graph = nullptr;
            const auto captured = hipStreamEndCapture(stream, &graph);
            if (captured == hipSuccess && graph && launched == hipSuccess) {
                if (hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != hipSuccess) exec = nullptr;
            }
            if (graph) hipGraphDestroy(graph);
        };
        capture_m1(ps, false, m1_hot_graph_);
        if (std::any_of(layers_.begin(), layers_.end(), [](const auto& lw) { return lw.m1_has_cold; })) {
            hipSetDevice(rt_.helper().id);
            capture_m1(rt_.helper_stream(), true, m1_cold_graph_);
            hipSetDevice(rt_.primary().id);
        }
    }
    const int n_layers = static_cast<int>(layers_.size());
    pre_graphs_.assign(n_layers, nullptr);
    shared_graphs_.assign(n_layers, nullptr);
    decode_layer_graphs_.assign(n_layers, nullptr);
    // GDN layers bake the active parity pool slot pointers; forward_token only
    // replays these graphs while gdn_parity_ matches this capture parity.
    decode_graphs_parity_ = gdn_parity_;

    for (int l = 0; l < n_layers; ++l) {
        hipGraph_t g = nullptr;
        if (hipStreamBeginCapture(ps, hipStreamCaptureModeRelaxed) != hipSuccess) { destroy_graphs(); return; }
        record_layer_pre(l, ps, false, false, nullptr, nullptr, nullptr, nullptr, nullptr, device_moe_decode_);
        if (hipStreamEndCapture(ps, &g) != hipSuccess || !g) { destroy_graphs(); return; }
        if (hipGraphInstantiate(&pre_graphs_[l], g, nullptr, nullptr, 0) != hipSuccess) {
            hipGraphDestroy(g);
            destroy_graphs();
            return;
        }
        upload_graph_exec(pre_graphs_[l], ps);
        hipGraphDestroy(g);

        hipGraph_t sg = nullptr;
        if (hipStreamBeginCapture(ps, hipStreamCaptureModeRelaxed) != hipSuccess) { destroy_graphs(); return; }
        record_layer_shared(l, ps);
        if (hipStreamEndCapture(ps, &sg) != hipSuccess || !sg) { destroy_graphs(); return; }
        if (hipGraphInstantiate(&shared_graphs_[l], sg, nullptr, nullptr, 0) != hipSuccess) {
            hipGraphDestroy(sg);
            destroy_graphs();
            return;
        }
        upload_graph_exec(shared_graphs_[l], ps);
        hipGraphDestroy(sg);

        if (device_moe_decode_) {
            const auto& cfg = model_.config();
            const auto& lw = layers_[l];
            const int H = static_cast<int>(cfg.embedding_length);
            const int FFN = static_cast<int>(cfg.expert_ffn_length);
            const int hc = static_cast<int>(cfg.hc_count);
            const int k_used = static_cast<int>(cfg.expert_used_count);
            hipGraph_t fg = nullptr;
            if (hipStreamBeginCapture(ps, hipStreamCaptureModeRelaxed) != hipSuccess) { destroy_graphs(); return; }
            record_layer_pre(l, ps, false, false, nullptr, nullptr, nullptr, nullptr, nullptr, true);
            record_layer_shared(l, ps);
            kernels::launch_fused_experts_r9700_device(
                lw.exp_gate_type, lw.exp_up_type, lw.exp_down_type,
                lw.hot_gate_vram, lw.hot_up_vram, lw.hot_down_vram,
                lw.exp_gate_stride, lw.exp_up_stride, lw.exp_down_stride,
                nullptr, d_router_ids_, d_router_w_, d_x_q8_1_, d_x_fp16_,
                d_hot_inter_, d_hot_out_, H, FFN, k_used, ps);
            kernels::launch_moe_combine_and_gr_write(d_sh_out_, d_hot_out_, dev0_ptr(s_cold_out_),
                                                     true, false, d_inject_, d_R_, H, hc, ps);
            if (hipStreamEndCapture(ps, &fg) != hipSuccess || !fg) { destroy_graphs(); return; }
            if (hipGraphInstantiate(&decode_layer_graphs_[l], fg, nullptr, nullptr, 0) != hipSuccess) {
                hipGraphDestroy(fg);
                destroy_graphs();
                return;
            }
            upload_graph_exec(decode_layer_graphs_[l], ps);
            hipGraphDestroy(fg);
        }
    }

    hipGraph_t lg = nullptr;
    if (hipStreamBeginCapture(ps, hipStreamCaptureModeRelaxed) != hipSuccess) { destroy_graphs(); return; }
    record_lm_head(ps);
    if (hipStreamEndCapture(ps, &lg) != hipSuccess || !lg) { destroy_graphs(); return; }
    if (hipGraphInstantiate(&lm_graph_, lg, nullptr, nullptr, 0) != hipSuccess) {
        hipGraphDestroy(lg);
        destroy_graphs();
        return;
    }
    upload_graph_exec(lm_graph_, ps);
    hipGraphDestroy(lg);

    // Capture the sparse QSA decode path (indexer top-K tile selection + tile-sparse split-K
    // attention) into dedicated HIP Graphs for 128K decode. The graph is captured at the max
    // position so every dynamically-sized node exists; per-step values are patched before each
    // launch via hipGraphExecKernelNodeSetParams (update_sparse_graph_nodes).
    pre_sparse_graphs_.assign(n_layers, nullptr);
    pre_sparse_srcs_.assign(n_layers, nullptr);
    pre_sparse_nodes_.assign(n_layers, SparseGraphNodes{});
    if (decode_index_enabled_) {
        const int save_pos = cur_pos_;
        cur_pos_ = max_seq_ - 1;
        for (int l = 0; l < n_layers; ++l) {
            const auto& lw = layers_[l];
            if (!lw.is_qsa || !lw.has_indexer || !idx_k_cache_[l]) continue;
            hipGraph_t sg = nullptr;
            if (hipStreamBeginCapture(ps, hipStreamCaptureModeRelaxed) != hipSuccess) break;
            record_layer_pre(l, ps, /*sparse=*/true, false, nullptr, nullptr, nullptr, nullptr, nullptr, device_moe_decode_);
            if (hipStreamEndCapture(ps, &sg) != hipSuccess || !sg) break;
            if (!find_sparse_graph_nodes(l, sg)) {
                hipGraphDestroy(sg);
                continue;
            }
            if (hipGraphInstantiate(&pre_sparse_graphs_[l], sg, nullptr, nullptr, 0) != hipSuccess) {
                hipGraphDestroy(sg);
                continue;
            }
            upload_graph_exec(pre_sparse_graphs_[l], ps);
            pre_sparse_srcs_[l] = sg;
        }
        cur_pos_ = save_pos;
    }

    graphs_ready_ = true;
}

// Locate the four dynamic kernel nodes inside a captured sparse QSA decode graph. Nodes are
// identified by launch geometry plus pointer-arg values captured at max position (cap_pos):
//   rope   : qsa_idx_q_norm_rope_batch_kernel (grid 4x1, blk 32)  kp[7]  = pos0
//   scores : decode_tile_scores              (grid tiles-40, blk 256)  gridDim.x = n_tiles - 40
//   sel    : decode_select_tiles             (grid 1, blk 256)    kp[2]  = n_tiles
//   splitk : qsa_decode_splitk_q8_kernel<1>  (grid n_kv x 32)     kp[15] = active tiles
bool UkaEngine::find_sparse_graph_nodes(int l, hipGraph_t g) {
    const auto& cfg = model_.config();
    size_t n_nodes = 0;
    if (hipGraphGetNodes(g, nullptr, &n_nodes) != hipSuccess || n_nodes == 0) return false;
    std::vector<hipGraphNode_t> nodes(n_nodes);
    if (hipGraphGetNodes(g, nodes.data(), &n_nodes) != hipSuccess) return false;

    const int cap_pos    = max_seq_ - 1;
    const int cap_tiles  = cap_pos / 32 + 1;
    const int cap_top_k  = std::min(64, int(cfg.indexer_top_k / 32));
    const int cap_active = std::min(cap_tiles, 40 + cap_top_k);
    const int n_kv       = static_cast<int>(cfg.head_count_kv);
    const int splitk_blk = static_cast<int>(cfg.head_count / cfg.head_count_kv) * 32;

    SparseGraphNodes nd{};
    auto argp = [](const hipKernelNodeParams& p, int i) {
        return *static_cast<void* const*>(p.kernelParams[i]);
    };
    auto argi = [](const hipKernelNodeParams& p, int i) {
        return *static_cast<const int*>(p.kernelParams[i]);
    };
    // Snapshot the node's kernelParams pointer array into private storage; the returned array
    // aliases node-owned memory that must not be written through.
    auto grab_args = [](const hipKernelNodeParams& p, std::vector<void*>& out, int n) {
        out.assign(p.kernelParams, p.kernelParams + n);
    };
    for (hipGraphNode_t n : nodes) {
        hipGraphNodeType t;
        if (hipGraphNodeGetType(n, &t) != hipSuccess || t != hipGraphNodeTypeKernel) continue;
        hipKernelNodeParams p{};
        if (hipGraphKernelNodeGetParams(n, &p) != hipSuccess || !p.kernelParams) continue;
        const dim3 gd = p.gridDim;
        const dim3 bd = p.blockDim;
        if (!nd.rope && bd.x == 32 && bd.y == 1 && bd.z == 1 &&
            gd.x == 4 && gd.y == 1 && gd.z == 1 &&
            argp(p, 0) == (exl3_ ? static_cast<void*>(exl3_index_) : static_cast<void*>(d_idx_raw_)) &&
            argp(p, 2) == static_cast<void*>(d_idx_query_) &&
            argi(p, 7) == cap_pos) {
            nd.rope = n;
            nd.rope_p = p;
            grab_args(p, nd.rope_args, 11);      // qsa_idx_q_norm_rope_batch_kernel
        } else if (!nd.scores && bd.x == 256 && bd.y == 1 && bd.z == 1 &&
                   gd.x == unsigned(cap_tiles - 40) && gd.y == 1 && gd.z == 1 &&
                   argp(p, 0) == static_cast<void*>(d_idx_query_) &&
                   argp(p, 2) == static_cast<void*>(d_idx_scores_)) {
            nd.scores = n;
            nd.scores_p = p;
            grab_args(p, nd.scores_args, 5);     // decode_tile_scores
        } else if (!nd.sel && bd.x == 256 && bd.y == 1 && bd.z == 1 &&
                   gd.x == 1 && gd.y == 1 && gd.z == 1 &&
                   argp(p, 0) == static_cast<void*>(d_idx_scores_) &&
                   argp(p, 1) == static_cast<void*>(d_idx_tiles_)) {
            nd.sel = n;
            nd.sel_p = p;
            grab_args(p, nd.sel_args, 6);        // decode_select_tiles
        } else if (!nd.splitk && bd.x == unsigned(splitk_blk) && bd.y == 1 && bd.z == 1 &&
                   gd.x == unsigned(n_kv) && gd.y == unsigned(kernels::kQsaDecodeSplits) && gd.z == 1 &&
                   argp(p, 0) == static_cast<void*>(d_q_fp16_) &&
                   argp(p, 14) == static_cast<void*>(d_idx_tiles_) &&
                   argi(p, 15) == cap_active) {
            nd.splitk = n;
            nd.splitk_p = p;
            grab_args(p, nd.splitk_args, 16);    // qsa_decode_splitk_q8_kernel
        }
    }
    if (!nd.rope || !nd.sel || !nd.splitk) return false; // scores node optional (small max_seq_)
    pre_sparse_nodes_[l] = nd;
    SparseGraphNodes& st = pre_sparse_nodes_[l];
    // Repoint the dynamic kernel args at per-layer storage owned by this struct so each
    // hipGraphExecKernelNodeSetParams picks up the freshly written per-step value. The
    // kernelParams arrays must point at our private copies: writing into the node-owned
    // array corrupts the source graph and aborts at hipGraphDestroy.
    st.rope_p.kernelParams    = st.rope_args.data();
    st.sel_p.kernelParams     = st.sel_args.data();
    st.splitk_p.kernelParams  = st.splitk_args.data();
    if (nd.scores) st.scores_p.kernelParams = st.scores_args.data();
    st.rope_p.kernelParams[7]   = &st.rope_pos0;
    st.sel_p.kernelParams[2]    = &st.sel_ntiles;
    st.splitk_p.kernelParams[15] = &st.splitk_active;
    return true;
}

void UkaEngine::update_sparse_graph_nodes(int l) {
    const auto& cfg = model_.config();
    SparseGraphNodes& nd = pre_sparse_nodes_[l];
    const int tiles  = cur_pos_ / 32 + 1;
    const int top_k  = std::min(64, int(cfg.indexer_top_k / 32));
    const int active = std::min(tiles, 40 + top_k);
    hipGraphExec_t exec = pre_sparse_graphs_[l];
    if (nd.rope) {
        nd.rope_pos0 = cur_pos_;
        hipGraphExecKernelNodeSetParams(exec, nd.rope, &nd.rope_p);
    }
    if (nd.scores) {
        nd.scores_p.gridDim.x = static_cast<unsigned>(std::max(1, tiles - 40));
        hipGraphExecKernelNodeSetParams(exec, nd.scores, &nd.scores_p);
    }
    if (nd.sel) {
        nd.sel_ntiles = tiles;
        hipGraphExecKernelNodeSetParams(exec, nd.sel, &nd.sel_p);
    }
    if (nd.splitk) {
        nd.splitk_active = active;
        hipGraphExecKernelNodeSetParams(exec, nd.splitk, &nd.splitk_p);
    }
}

void UkaEngine::reset_state() {
    ckpt_live_had_vision_ = false;
    hipSetDevice(rt_.primary().id);
    const auto& cfg = model_.config();
    const int n_layers = static_cast<int>(cfg.block_count);
    // Drain any in-flight async GDN commit before zeroing pool slot 0.
    if (gdn_commit_stream_) hipStreamSynchronize(gdn_commit_stream_);
    gdn_parity_ = 0;
    for (int l = 0; l < n_layers; ++l) {
        if (gdn_state_[l]) {
            hipMemset(gdn_state_[l], 0, size_t(cfg.ssm_state_size) * cfg.ssm_time_step_rank * cfg.ssm_state_size * sizeof(float));
            hipMemset(gdn_conv_state_[l], 0, size_t(gdn_width_) * (cfg.ssm_conv_kernel - 1) * sizeof(float));
        }
        if (k_cache_[l]) {
            const size_t bytes = size_t(cfg.head_count_kv) * max_seq_ * cfg.key_length * sizeof(__half);
            hipMemset(k_cache_[l], 0, bytes);
            hipMemset(v_cache_[l], 0, bytes);
        }
        if (k_cache_q8_[l]) {
            const size_t qbytes = size_t(cfg.head_count_kv) * max_seq_ * cfg.key_length * sizeof(int8_t);
            const size_t sbytes = size_t(cfg.head_count_kv) * max_seq_ * (cfg.key_length / 32) * sizeof(__half);
            hipMemset(k_cache_q8_[l], 0, qbytes);
            hipMemset(v_cache_q8_[l], 0, qbytes);
            hipMemset(k_scale_q8_[l], 0, sbytes);
            hipMemset(v_scale_q8_[l], 0, sbytes);
        }
        if (idx_k_cache_[l]) {
            hipMemset(idx_k_cache_[l], 0, size_t((max_seq_ + 3) / 4) * cfg.indexer_key_length * sizeof(__half));
        }
    }
    if (ple_hist_dev_) {
        hipMemset(ple_hist_dev_, 0, size_t(cfg.embedding_length) * cfg.hc_count * 9 * sizeof(float));
    }
    cur_pos_ = 0;
    decode_index_valid_ = true;
    cached_tokens_.clear();
    hist_ops_.clear();
    if (d_tok_hist_) {
        hipMemset(d_tok_hist_, 0, size_t(tok_.vocab_size()) * sizeof(uint32_t));
    }
    ple_prev_[0] = -1;
    ple_prev_[1] = -1;
    mtp_.reset();
    dflash2_.reset();
    dfork_.pmi().new_context();
    target_rows_.reset();
    unispec_.reset();
    if (expert_aware_) {
        expert_tracker_.reset();   // routing locality is per-sequence
        expert_pending_.clear();
        expert_step_union_.clear();
    }
    if (suffix_drafter_) suffix_drafter_->reset();
}

bool UkaEngine::ensure_ckpt_stage(std::string& err) {
    if (ckpt_stage_) return true;
    hipError_t st = hipHostMalloc(&ckpt_stage_, kCkptStageBytes, hipHostMallocDefault);
    if (st != hipSuccess) {
        err = std::string("checkpoint stage hipHostMalloc failed: ") + hipGetErrorString(st);
        return false;
    }
    return true;
}

// Chunked D2H into pageable host memory via the pinned staging buffer (~4-5 GB/s
// effective on OCuLink vs ~2-3 GB/s for direct pageable copies).
bool UkaEngine::ckpt_d2h(uint8_t* dst_host, const void* src_dev, size_t bytes, hipStream_t ps, std::string& err) {
    const uint8_t* src = static_cast<const uint8_t*>(src_dev);
    for (size_t off = 0; off < bytes; off += kCkptStageBytes) {
        const size_t n = std::min(kCkptStageBytes, bytes - off);
        hipError_t st = hipMemcpyAsync(ckpt_stage_, src + off, n, hipMemcpyDeviceToHost, ps);
        if (st == hipSuccess) st = hipStreamSynchronize(ps);
        if (st != hipSuccess) {
            err = std::string("checkpoint D2H failed: ") + hipGetErrorString(st);
            return false;
        }
        std::memcpy(dst_host + off, ckpt_stage_, n);
    }
    return true;
}

bool UkaEngine::ckpt_h2d(void* dst_dev, const uint8_t* src_host, size_t bytes, hipStream_t ps, std::string& err) {
    uint8_t* dst = static_cast<uint8_t*>(dst_dev);
    for (size_t off = 0; off < bytes; off += kCkptStageBytes) {
        const size_t n = std::min(kCkptStageBytes, bytes - off);
        std::memcpy(ckpt_stage_, src_host + off, n);
        hipError_t st = hipMemcpyAsync(dst + off, ckpt_stage_, n, hipMemcpyHostToDevice, ps);
        if (st == hipSuccess) st = hipStreamSynchronize(ps); // stage-reuse barrier
        if (st != hipSuccess) {
            err = std::string("checkpoint H2D failed: ") + hipGetErrorString(st);
            return false;
        }
    }
    return true;
}

void UkaEngine::init_prefix_disk() {
    const char* dir = std::getenv("UKA_PREFIX_DISK_DIR");
    if (!dir || !*dir) return;
    size_t gb = 32;
    if (const char* value = std::getenv("UKA_PREFIX_DISK_MAX_GB")) {
        const char* end = value + std::strlen(value);
        const auto parsed = std::from_chars(value, end, gb);
        if (parsed.ec != std::errc{} || parsed.ptr != end || gb > (SIZE_MAX >> 30)) {
            std::fprintf(stderr, "[uka] Invalid UKA_PREFIX_DISK_MAX_GB\n");
            return;
        }
    }
    if (gb == 0) return;
    // These modes carry additional state outside SequenceCheckpoint.
    if (mtp_.is_loaded() || dfly2_ckpt_.loaded || dfly2_exporter_) {
        std::fprintf(stderr, "[uka] Disk checkpoints unavailable with MTP or DFly2\n");
        return;
    }

    std::vector<std::string> files{"/proc/self/exe"};
    for (const auto& shard : model_.shards()) files.push_back(shard.path);
    if (exl3_) {
        std::error_code ec;
        std::vector<std::string> shards;
        for (std::filesystem::directory_iterator it(exl3_dir_, ec), end;
             !ec && it != end; it.increment(ec)) {
            if (it->path().extension() == ".safetensors" || it->path().extension() == ".json")
                shards.push_back(it->path().string());
        }
        if (ec || shards.empty()) {
            std::fprintf(stderr, "[uka] Could not identify EXL3 files for disk checkpoints\n");
            return;
        }
        std::sort(shards.begin(), shards.end());
        files.insert(files.end(), shards.begin(), shards.end());
    }
    if (!ckpt_dflash_file_.empty()) files.push_back(ckpt_dflash_file_);
    int runtime_version = 0;
    if (hipRuntimeGetVersion(&runtime_version) != hipSuccess) return;
    std::string config = std::to_string(runtime_version) + "/" +
        rt_.primary().arch + "/" + (rt_.has_helper() ? rt_.helper().arch : "") + "/" +
        std::to_string(max_seq_) + "/" + std::to_string(kv_int8_) + "/" +
        std::to_string(ckpt_placement_) + "/" + std::to_string(bool(exl3_)) + "/" +
        std::to_string(dflash2_.is_loaded()) + "/" + std::to_string(ban_penalty_);
    if (!h_ban_mask_.empty())
        config.append(reinterpret_cast<const char*>(h_ban_mask_.data()), h_ban_mask_.size());
    std::vector<std::string_view> settings;
    for (char** env = ::environ; *env; ++env) {
        std::string_view setting(*env);
        if ((setting.starts_with("UKA_") && !setting.starts_with("UKA_CKPT_") &&
             !setting.starts_with("UKA_PREFIX_")) || setting.starts_with("HSA_") ||
            setting.starts_with("HIP_") || setting.starts_with("ROCR_")) {
            settings.push_back(setting);
        }
    }
    std::sort(settings.begin(), settings.end());
    for (auto setting : settings) {
        config.push_back('\0');
        config.append(setting);
    }
    ckpt_disk_enabled_ = ckpt_disk_.open(dir, gb << 30, checkpoint_identity(files, config), max_seq_);
    if (!ckpt_disk_enabled_) {
        std::fprintf(stderr, "[uka] Could not initialize disk checkpoints at %s\n", dir);
        return;
    }
    ckpt_store_.on_evict([this](const SequenceCheckpoint& ck) {
        if (ck.disk_eligible && !ckpt_disk_.save(ck, true))
            std::fprintf(stderr, "[uka] Disk checkpoint eviction save failed\n");
    });
}

bool UkaEngine::disk_sampling_compatible() const {
    return sampling_.temperature == 0.0f && sampling_.repeat_penalty == 1.0f;
}

int UkaEngine::prefill_checkpoint_alignment() const {
    if (exl3_) return 512;
    return (max_seq_ <= 65536) ? 4096 : 1024;
}

void UkaEngine::maybe_save_aligned_prefill_checkpoint(int abs_end_pos, bool had_vision) {
    static const bool enabled = []() {
        const char* e = std::getenv("UKA_CKPT_AUTOSAVE");
        const char* p = std::getenv("UKA_PREFIX_CHECKPOINT");
        return (e && e[0] == '1') || (p && p[0] == '1');
    }();
    if (!enabled && !ckpt_disk_enabled_) return;
    const int alignment = prefill_checkpoint_alignment();
    if (alignment <= 0 || abs_end_pos <= 0 || (abs_end_pos % alignment) == 0) return;
    const int target = (abs_end_pos / alignment) * alignment;
    if (target <= 0 || cur_pos_ != target) return;
    std::string ck_err;
    if (!save_checkpoint("", ck_err, -1, had_vision)) {
        std::fprintf(stderr, "[uka] aligned prefill checkpoint save failed: %s\n", ck_err.c_str());
    }
}

bool UkaEngine::save_checkpoint(const std::string& key_in, std::string& err, int32_t next_token_hint,
                                bool had_vision, bool continuation_safe) {
    if (layers_.empty()) {
        err = "save_checkpoint requires a loaded model";
        return false;
    }
    if (cached_tokens_.size() != static_cast<size_t>(cur_pos_)) {
        err = "save_checkpoint: engine state inconsistent (cur_pos != cached tokens)";
        return false;
    }
    if (!ensure_ckpt_stage(err)) return false;
    hipSetDevice(rt_.primary().id);
    hipStream_t ps = rt_.primary_stream();
    const auto& cfg = model_.config();
    const int n_layers = static_cast<int>(layers_.size());
    const size_t n_kv = cfg.head_count_kv;
    const size_t pos = static_cast<size_t>(cur_pos_);

    SequenceCheckpoint ck;
    char auto_key[32];
    if (key_in.empty()) {
        std::snprintf(auto_key, sizeof(auto_key), "auto:%016llx",
                      static_cast<unsigned long long>(ckpt_hash_tokens(cached_tokens_)));
        ck.key = auto_key;
    } else {
        ck.key = key_in;
    }
    ck.tokens = cached_tokens_;
    ck.cur_pos = cur_pos_;
    ck.ple_prev[0] = ple_prev_[0];
    ck.ple_prev[1] = ple_prev_[1];
    ck.decode_index_valid = decode_index_valid_;
    ck.had_vision = had_vision || (ckpt_disk_enabled_ && ckpt_live_had_vision_);
    ck.kv_int8 = kv_int8_;
    ck.next_token_hint = next_token_hint;
    ck.continuation_safe = continuation_safe;

    char name[64];
    // Contiguous single-tensor dump
    auto snap = [&](const char* fmt, int l, const void* dev, size_t bytes) -> bool {
        CheckpointBlob b;
        std::snprintf(name, sizeof(name), fmt, l);
        b.name = name;
        b.bytes.resize(bytes);
        if (!ckpt_d2h(b.bytes.data(), dev, bytes, ps, err)) return false;
        ck.blobs.push_back(std::move(b));
        return true;
    };
    // Compact multi-head KV dump: [n_kv heads, pos rows each] (drops the max_seq tail)
    auto snap_kv = [&](const char* fmt, int l, const void* dev, size_t head_stride_elems,
                       size_t head_bytes, size_t elem_size) -> bool {
        CheckpointBlob b;
        std::snprintf(name, sizeof(name), fmt, l);
        b.name = name;
        b.bytes.resize(n_kv * head_bytes);
        for (size_t h = 0; h < n_kv; ++h) {
            const uint8_t* src = static_cast<const uint8_t*>(dev) + h * head_stride_elems * elem_size;
            if (!ckpt_d2h(b.bytes.data() + h * head_bytes, src, head_bytes, ps, err)) return false;
        }
        ck.blobs.push_back(std::move(b));
        return true;
    };

    // Drain any in-flight async commit, then read the ACTIVE parity slot
    // (the committed state may live in pool slot 1 after verify steps).
    gdn_commit_wait(ps);
    for (int l = 0; l < n_layers; ++l) {
        if (gdn_state_[l]) {
            if (!snap("gdn_state[%d]", l, gdn_state_base(l),
                      size_t(cfg.ssm_state_size) * cfg.ssm_time_step_rank * cfg.ssm_state_size * sizeof(float)) ||
                !snap("gdn_conv[%d]", l, gdn_conv_base(l),
                      size_t(gdn_width_) * (cfg.ssm_conv_kernel - 1) * sizeof(float))) {
                return false;
            }
        }
        const size_t kv_stride = size_t(max_seq_) * cfg.key_length;
        const size_t pos_rows = pos * cfg.key_length;
        if (kv_int8_) {
            if (k_cache_q8_[l] &&
                (!snap_kv("k_q8[%d]", l, k_cache_q8_[l], kv_stride, pos_rows, 1) ||
                 !snap_kv("v_q8[%d]", l, v_cache_q8_[l], kv_stride, pos_rows, 1) ||
                 !snap_kv("ks_q8[%d]", l, k_scale_q8_[l], size_t(max_seq_) * (cfg.key_length / 32),
                          pos * (cfg.key_length / 32) * sizeof(__half), sizeof(__half)) ||
                 !snap_kv("vs_q8[%d]", l, v_scale_q8_[l], size_t(max_seq_) * (cfg.key_length / 32),
                          pos * (cfg.key_length / 32) * sizeof(__half), sizeof(__half)))) {
                return false;
            }
        } else if (k_cache_[l] &&
                   (!snap_kv("k[%d]", l, k_cache_[l], kv_stride, pos_rows * sizeof(__half), sizeof(__half)) ||
                    !snap_kv("v[%d]", l, v_cache_[l], kv_stride, pos_rows * sizeof(__half), sizeof(__half)))) {
            return false;
        }
        if (idx_k_cache_[l]) {
            const size_t idx_rows = (pos + 3) >> 2; // incl. partial-block running average row
            if (!snap("idx_k[%d]", l, idx_k_cache_[l],
                      idx_rows * cfg.indexer_key_length * sizeof(__half))) {
                return false;
            }
        }
    }
    if (ple_hist_dev_ &&
        !snap("ple_hist", -1, ple_hist_dev_,
              size_t(cfg.embedding_length) * cfg.hc_count * 9 * sizeof(float))) {
        return false;
    }
    if (dflash2_.is_loaded()) {
        // DFlash2 acceptance parity depends on the persistent ring-KV context
        // and its contiguous commit high-water mark. The canonical capture taps
        // are the last committed token's hidden-state input, not disposable
        // weights or batch scratch, so snapshot them as well when present.
        ck.dflash_ctx_next = dflash2_.committed_hi();
        for (int l = 0; l < dflash2_.num_layers(); ++l) {
            if (!dflash2_.ring_k(l) || !dflash2_.ring_v(l) ||
                !snap("dflash2_ring_k[%d]", l, dflash2_.ring_k(l), dflash2_.ring_bytes_per_tensor()) ||
                !snap("dflash2_ring_v[%d]", l, dflash2_.ring_v(l), dflash2_.ring_bytes_per_tensor())) {
                err = "save_checkpoint: DFlash2 ring state incomplete";
                return false;
            }
        }
        if (d_dflash_cap_ &&
            !snap("dflash2_hidden", -1, d_dflash_cap_,
                  size_t(spec_tap_width(static_cast<int>(cfg.embedding_length))) * sizeof(float))) {
            return false;
        }
    }
    hipStreamSynchronize(ps);

    const size_t bytes = ck.tokens.size() * sizeof(int32_t) +
        [&]() { size_t s = 0; for (const auto& b : ck.blobs) s += b.bytes.size(); return s; }();
    const std::string key = ck.key;
    bool disk_saved = false;
    if (ckpt_disk_enabled_ && !ck.had_vision && ck.continuation_safe && disk_sampling_compatible()) {
        const bool aligned = cur_pos_ > 0 && cur_pos_ % prefill_checkpoint_alignment() == 0;
        const bool ram_fits = bytes <= ckpt_store_.max_bytes() && ckpt_store_.max_slots() > 0;
        const bool explicit_save = !key_in.empty();
        if (explicit_save || (aligned && !ram_fits)) {
            disk_saved = ckpt_disk_.save(ck, true);
            if (!disk_saved) std::fprintf(stderr, "[uka] Disk checkpoint save failed\n");
        }
        ck.disk_eligible = aligned && !disk_saved;
    }
    if (!ckpt_store_.put(std::move(ck))) {
        if (disk_saved) return true;
        err = "save_checkpoint: snapshot (" + std::to_string(bytes >> 20) +
              " MiB) exceeds the UKA_CKPT_MAX_MB budget";
        return false;
    }
    std::fprintf(stderr, "[uka] Checkpoint '%s' saved: pos=%d, %.1f MiB RAM (%zu slots, %.1f MiB total)\n",
                 key.c_str(), cur_pos_, double(bytes) / (1 << 20),
                 ckpt_store_.size(), double(ckpt_store_.total_bytes()) / (1 << 20));
    return true;
}

namespace {

// Two pinned staging slices let the CPU fill one slice while HIP uploads
// the other. Each slice is reusable only after its transfer has completed.
class DiskCheckpointUpload {
public:
    DiskCheckpointUpload(uint8_t* stage, size_t stage_bytes, hipStream_t stream)
        : stage_(stage), slice_bytes_(stage_bytes / 2), stream_(stream) {}
    ~DiskCheckpointUpload() {
        if (submitted_) hipStreamSynchronize(stream_);
        for (auto event : ready_) {
            if (event) hipEventDestroy(event);
        }
    }

    hipError_t copy(void* dst, const uint8_t* src, size_t bytes) {
        for (size_t offset = 0; offset < bytes; offset += slice_bytes_) {
            auto& event = ready_[next_];
            auto status = event ? hipEventSynchronize(event)
                                : hipEventCreateWithFlags(&event, hipEventDisableTiming);
            if (status != hipSuccess) return status;
            auto* staging = stage_ + next_ * slice_bytes_;
            const size_t count = std::min(slice_bytes_, bytes - offset);
            std::memcpy(staging, src + offset, count);
            status = hipMemcpyAsync(static_cast<uint8_t*>(dst) + offset, staging, count,
                                    hipMemcpyHostToDevice, stream_);
            if (status != hipSuccess) return status;
            submitted_ = true;
            status = hipEventRecord(event, stream_);
            if (status != hipSuccess) return status;
            next_ ^= 1;
        }
        return hipSuccess;
    }

    hipError_t finish() {
        if (!submitted_) return hipSuccess;
        submitted_ = false;
        return hipStreamSynchronize(stream_);
    }

private:
    uint8_t* stage_;
    size_t slice_bytes_;
    hipStream_t stream_;
    hipEvent_t ready_[2]{};
    size_t next_ = 0;
    bool submitted_ = false;
};

} // namespace

// H2D-restore every committed tensor + rebuild all host-derived state so the
// engine resumes exactly at ck.cur_pos with zero drift.
bool UkaEngine::restore_checkpoint_state_(const SequenceCheckpoint& ck, std::string& err) {
    if (ck.kv_int8 != kv_int8_) {
        err = "checkpoint KV layout differs from --kv-int8 mode";
        return false;
    }
    if (ck.cur_pos < 0 || ck.cur_pos > max_seq_ ||
        ck.tokens.size() != static_cast<size_t>(ck.cur_pos)) {
        err = "checkpoint metadata inconsistent";
        return false;
    }
    if (!ensure_ckpt_stage(err)) return false;
    hipSetDevice(rt_.primary().id);
    hipStream_t ps = rt_.primary_stream();
    const auto& cfg = model_.config();
    const int n_layers = static_cast<int>(layers_.size());
    const size_t n_kv = cfg.head_count_kv;
    const size_t pos = static_cast<size_t>(ck.cur_pos);
    // The restore writes slot 0 below; drop any in-flight commit and make
    // slot 0 the active parity base again.
    if (gdn_commit_stream_) hipStreamSynchronize(gdn_commit_stream_);
    gdn_parity_ = 0;

    std::unordered_map<std::string, const CheckpointBlob*> blobs;
    for (const auto& b : ck.blobs) blobs[b.name] = &b;

    DiskCheckpointUpload upload(ckpt_stage_, kCkptStageBytes, ps);
    auto copy = [&](void* dst, const uint8_t* src, size_t bytes) {
        if (!ck.disk_origin) return ckpt_h2d(dst, src, bytes, ps, err);
        const auto status = upload.copy(dst, src, bytes);
        if (status == hipSuccess) return true;
        err = std::string("disk checkpoint H2D failed: ") + hipGetErrorString(status);
        return false;
    };

    char name[64];
    auto load = [&](const char* fmt, int l, void* dev, size_t bytes) -> bool {
        std::snprintf(name, sizeof(name), fmt, l);
        auto it = blobs.find(name);
        if (it == blobs.end() || it->second->bytes.size() != bytes) {
            err = std::string("checkpoint blob '") + name + "' missing or wrong size";
            return false;
        }
        return copy(dev, it->second->bytes.data(), bytes);
    };
    auto load_kv = [&](const char* fmt, int l, void* dev, size_t head_stride_elems,
                       size_t head_bytes, size_t elem_size) -> bool {
        std::snprintf(name, sizeof(name), fmt, l);
        auto it = blobs.find(name);
        if (it == blobs.end() || it->second->bytes.size() != n_kv * head_bytes) {
            err = std::string("checkpoint blob '") + name + "' missing or wrong size";
            return false;
        }
        const uint8_t* src = it->second->bytes.data();
        for (size_t h = 0; h < n_kv; ++h) {
            uint8_t* dst = static_cast<uint8_t*>(dev) + h * head_stride_elems * elem_size;
            if (!copy(dst, src + h * head_bytes, head_bytes)) return false;
        }
        return true;
    };

    for (int l = 0; l < n_layers; ++l) {
        if (gdn_state_[l] &&
            (!load("gdn_state[%d]", l, gdn_state_[l],
                   size_t(cfg.ssm_state_size) * cfg.ssm_time_step_rank * cfg.ssm_state_size * sizeof(float)) ||
             !load("gdn_conv[%d]", l, gdn_conv_state_[l],
                   size_t(gdn_width_) * (cfg.ssm_conv_kernel - 1) * sizeof(float)))) {
            return false;
        }
        const size_t kv_stride = size_t(max_seq_) * cfg.key_length;
        const size_t pos_rows = pos * cfg.key_length;
        if (kv_int8_) {
            if (k_cache_q8_[l] &&
                (!load_kv("k_q8[%d]", l, k_cache_q8_[l], kv_stride, pos_rows, 1) ||
                 !load_kv("v_q8[%d]", l, v_cache_q8_[l], kv_stride, pos_rows, 1) ||
                 !load_kv("ks_q8[%d]", l, k_scale_q8_[l], size_t(max_seq_) * (cfg.key_length / 32),
                          pos * (cfg.key_length / 32) * sizeof(__half), sizeof(__half)) ||
                 !load_kv("vs_q8[%d]", l, v_scale_q8_[l], size_t(max_seq_) * (cfg.key_length / 32),
                          pos * (cfg.key_length / 32) * sizeof(__half), sizeof(__half)))) {
                return false;
            }
        } else if (k_cache_[l] &&
                   (!load_kv("k[%d]", l, k_cache_[l], kv_stride, pos_rows * sizeof(__half), sizeof(__half)) ||
                    !load_kv("v[%d]", l, v_cache_[l], kv_stride, pos_rows * sizeof(__half), sizeof(__half)))) {
            return false;
        }
        if (idx_k_cache_[l] &&
            !load("idx_k[%d]", l, idx_k_cache_[l],
                  ((pos + 3) >> 2) * cfg.indexer_key_length * sizeof(__half))) {
            return false;
        }
    }
    if (ple_hist_dev_ &&
        !load("ple_hist", -1, ple_hist_dev_,
              size_t(cfg.embedding_length) * cfg.hc_count * 9 * sizeof(float))) {
        return false;
    }
    if (dflash2_.is_loaded()) {
        if (ck.dflash_ctx_next < 0) {
            err = "checkpoint missing DFlash2 committed-context metadata";
            return false;
        }
        for (int l = 0; l < dflash2_.num_layers(); ++l) {
            if (!dflash2_.ring_k(l) || !dflash2_.ring_v(l) ||
                !load("dflash2_ring_k[%d]", l, dflash2_.ring_k(l), dflash2_.ring_bytes_per_tensor()) ||
                !load("dflash2_ring_v[%d]", l, dflash2_.ring_v(l), dflash2_.ring_bytes_per_tensor())) {
                return false;
            }
        }
        if (d_dflash_cap_ &&
            !load("dflash2_hidden", -1, d_dflash_cap_,
                  size_t(spec_tap_width(static_cast<int>(cfg.embedding_length))) * sizeof(float))) {
            return false;
        }
        dflash2_.set_committed_hi(ck.dflash_ctx_next);
    }

    if (const auto status = upload.finish(); status != hipSuccess) {
        err = std::string("disk checkpoint H2D synchronization failed: ") + hipGetErrorString(status);
        return false;
    }
    // Logical state + host-side derived state
    ckpt_live_had_vision_ = ck.had_vision;
    cur_pos_ = ck.cur_pos;
    ple_prev_[0] = ck.ple_prev[0];
    ple_prev_[1] = ck.ple_prev[1];
    decode_index_valid_ = ck.decode_index_valid;
    cached_tokens_ = ck.tokens;
    hist_ops_.clear();
    if (d_tok_hist_) {
        // Rebuild the repeat-penalty window: last kRepeatHistWindow tokens, +1 each.
        hipMemsetAsync(d_tok_hist_, 0, size_t(tok_.vocab_size()) * sizeof(uint32_t), ps);
        const int V = static_cast<int>(tok_.vocab_size());
        const size_t n = cached_tokens_.size();
        const size_t beg = (n > kRepeatHistWindow) ? (n - kRepeatHistWindow) : 0;
        for (size_t i = beg; i < n; ++i) {
            const int32_t t = cached_tokens_[i];
            if (t >= 0 && t < V) {
                hist_ops_.push_back(t);
                hist_ops_.push_back(+1);
            }
        }
    }
    hipStreamSynchronize(ps);
    mtp_.reset();
    target_rows_.reset();
    unispec_.reset();
    if (!cached_tokens_.empty()) {
        unispec_.note_committed(cached_tokens_.data(),
                                static_cast<int32_t>(cached_tokens_.size()));
    }
    if (dfork_.params().jp_graft.enabled) {
        dfork_.pmi().new_context();
        if (!cached_tokens_.empty())
            dfork_.pmi().add_tokens(cached_tokens_.data(), cached_tokens_.size());
    }
    if (suffix_drafter_) {
        suffix_drafter_->reset();
        if (!cached_tokens_.empty()) {
            suffix_drafter_->append_tokens(cached_tokens_.data(), cached_tokens_.size());
        }
    }
    return true;
}

void UkaEngine::set_sampling(const SamplingParams& sp) {
    // temperature / repeat_penalty decide the fused-vs-unfused LM-head argmax
    // and are baked into captured HIP graphs — recapture them on change.
    const bool lm_rebuild =
        sp.temperature != sampling_.temperature ||
        sp.repeat_penalty != sampling_.repeat_penalty;
    sampling_ = sp;
    if (sp.seed != 0) {
        rng_.seed(sp.seed);
    } else {
        std::random_device rd;
        uint64_t s = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
        rng_.seed(s ? s : 0x554B4132303236ULL);
    }
    if (lm_rebuild) rebuild_lm_graphs();
}

// Greedy fused LM-head predicates. Every input is either static (env, weight
// type, reserved workspace) or triggers rebuild_lm_graphs() when it changes
// (temperature / repeat_penalty via set_sampling, ban args via the ban-mask
// rebuild, suffix_drafter_ via enable_suffix_draft) — so a captured graph
// always agrees with the predicate at replay time.
bool UkaEngine::lmhead_decode_fused() const {
    static const bool disabled = std::getenv("UKA_NO_FUSED_LMHEAD") != nullptr;
    if (disabled || !lmhead_ws_ready_ || !s_next_tok_) return false;
    // Teacher export needs the full d_logits_ row per token, which the fused
    // argmax epilogue deliberately never materializes.
    if (dfly2_exporter_) return false;
    if (sampling_.temperature > 0.0f) return false;
    if (sampling_.repeat_penalty > 1.0f && !d_tok_hist_) return false;
    if (exl3_) {
        const Exl3Matrix& w = w_output_.matrix;
        return w.valid() && w.rows % 128 == 0 && w.cols % 128 == 0 &&
               w.bits_x2() >= 3 && (w.bits_x2() <= 8 || w.bits_x2() == 12);
    }
    return w_output_.type == TensorType::UKA_Q8;
}

bool UkaEngine::lmhead_verify_fused() const {
    if (!lmhead_decode_fused()) return false;
    // With a suffix drafter + repeat penalty, accepted tokens mutate the GPU
    // histogram between verify positions — keep the sequential per-row
    // sampling loop for that case.
    if (sampling_.repeat_penalty > 1.0f && suffix_drafter_) return false;
    return true;
}

void UkaEngine::rebuild_lm_graphs() {
    // Recapture the LM-head decode graph and all ready verify graphs (same
    // capture pattern as the ban-mask rebuild).
    if (graphs_ready_) {
        hipSetDevice(rt_.primary().id);
        destroy_m1_decode_graphs();
        if (lm_graph_) { hipGraphExecDestroy(lm_graph_); lm_graph_ = nullptr; }
        hipGraph_t lg = nullptr;
        hipStream_t ps = rt_.primary_stream();
        if (hipStreamBeginCapture(ps, hipStreamCaptureModeRelaxed) == hipSuccess) {
            record_lm_head(ps);
            if (hipStreamEndCapture(ps, &lg) == hipSuccess && lg) {
                hipGraphInstantiate(&lm_graph_, lg, nullptr, nullptr, 0);
                upload_graph_exec(lm_graph_, ps);
                hipGraphDestroy(lg);
            }
        }
    }
    if (verify_ready_) {
        std::vector<int> rebuild_ts;
        for (int t = 1; t <= kMaxVerifyT; ++t) {
            if (v_graphs_[t].ready) rebuild_ts.push_back(t);
        }
        destroy_verify_graphs();
        for (int t : rebuild_ts) build_verify_graphs(t);
    }
}

// Queue GPU token-histogram deltas for cached_tokens_[first_idx, first_idx+count).
// The histogram mirrors the CPU sampler's penalty window = last kRepeatHistWindow tokens:
// each appended token enters the window (+1); the token sliding out of the window (-1)
// is cached_tokens_[j - kRepeatHistWindow].
void UkaEngine::hist_note_appended(size_t first_idx, size_t count) {
    const int V = static_cast<int>(tok_.vocab_size());
    for (size_t j = first_idx; j < first_idx + count && j < cached_tokens_.size(); ++j) {
        const int32_t add = cached_tokens_[j];
        if (add >= 0 && add < V) {
            hist_ops_.push_back(add);
            hist_ops_.push_back(+1);
        }
        if (j >= kRepeatHistWindow) {
            const int32_t del = cached_tokens_[j - kRepeatHistWindow];
            if (del >= 0 && del < V) {
                hist_ops_.push_back(del);
                hist_ops_.push_back(-1);
            }
        }
    }
}

// Flush pending (token, delta) ops to the GPU histogram. Stream-ordered before the
// sampling/argmax kernel that consumes it — zero extra syncs.
void UkaEngine::hist_flush(hipStream_t ps) {
    if (!d_tok_hist_ || hist_ops_.empty()) return;
    const size_t total = hist_ops_.size() / 2;
    for (size_t off = 0; off < total; off += kHistOpCap) {
        const int n = static_cast<int>(std::min<size_t>(kHistOpCap, total - off));
        hipMemcpyAsync(d_hist_ops_, hist_ops_.data() + 2 * off,
                       size_t(n) * 2 * sizeof(int32_t), hipMemcpyHostToDevice, ps);
        kernels::launch_hist_apply_ops(d_tok_hist_, d_hist_ops_, n, ps);
    }
    hist_ops_.clear();
}

int32_t UkaEngine::sample_from_logits(const float* d_logits, int vocab_size, hipStream_t ps) {
    // GPU-resident path: sorting-free Top-K/Top-P sampling (or argmax for temp<=0) with
    // repeat penalty + ban mask applied on-device from the 128-token window histogram.
    // No 248K-logit D2H copy; the CPU sampler below is only a degenerate fallback.
    const float rp = sampling_.repeat_penalty;
    const bool penalize = (rp > 1.0f) || (ban_penalty_ != 0.0f);
    if (s_next_tok_ && (!penalize || d_tok_hist_)) {
        if (sampling_.temperature <= 0.0f) {
            hist_flush(ps);
            const float* logits_in = d_logits;
            if (penalize) {
                kernels::launch_apply_logit_bias(d_logits, d_pen_logits_, vocab_size,
                                                 d_ban_mask_, ban_penalty_,
                                                 (rp > 1.0f) ? d_tok_hist_ : nullptr, rp, ps);
                logits_in = d_pen_logits_;
            }
            kernels::launch_gpu_argmax_fast(logits_in, dev0_ptr(s_next_tok_), vocab_size, ps);
            hipStreamSynchronize(ps);
            return *s_next_tok_;
        }
        const float* logits_in = d_logits;
        if (penalize) {
            hist_flush(ps);
            kernels::launch_apply_logit_bias(d_logits, d_pen_logits_, vocab_size,
                                             d_ban_mask_, ban_penalty_,
                                             (rp > 1.0f) ? d_tok_hist_ : nullptr, rp, ps);
            logits_in = d_pen_logits_;
        }
        const int K = std::clamp(sampling_.top_k > 0 ? sampling_.top_k : 256, 1, vocab_size);
        kernels::launch_gpu_sample_top_kp(logits_in, dev0_ptr(s_next_tok_), vocab_size,
                                          sampling_.temperature, K, sampling_.top_p, rng_(), ps);
        hipStreamSynchronize(ps);
        return *s_next_tok_;
    }
    if (!h_sample_logits_) {
        hipHostMalloc(&h_sample_logits_, size_t(vocab_size) * sizeof(float), hipHostMallocDefault);
    }
    hipMemcpyAsync(h_sample_logits_, d_logits, size_t(vocab_size) * sizeof(float), hipMemcpyDeviceToHost, ps);
    hipStreamSynchronize(ps);

    float* logits = h_sample_logits_;
    // Apply Chinese token filter mask on host if active
    if (!h_ban_mask_.empty() && static_cast<int>(h_ban_mask_.size()) == vocab_size && ban_penalty_ != 0.0f) {
        const bool hard = std::isinf(ban_penalty_);
        for (int i = 0; i < vocab_size; ++i) {
            if (h_ban_mask_[i]) logits[i] = hard ? -1e30f : (logits[i] + ban_penalty_);
        }
    }
    // Apply repeat penalty over last 128 tokens if enabled
    if (sampling_.repeat_penalty > 1.0f && !cached_tokens_.empty()) {
        const size_t n = cached_tokens_.size();
        const size_t beg = (n > 128) ? (n - 128) : 0;
        const float rp = sampling_.repeat_penalty;
        for (size_t i = beg; i < n; ++i) {
            const int32_t tid = cached_tokens_[i];
            if (tid >= 0 && tid < vocab_size) {
                logits[tid] = (logits[tid] > 0.0f) ? (logits[tid] / rp) : (logits[tid] * rp);
            }
        }
    }

    if (sampling_.temperature <= 0.0f) {
        int32_t best = 0;
        float best_v = logits[0];
        for (int i = 1; i < vocab_size; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return best;
    }

    const int K = std::clamp(sampling_.top_k > 0 ? sampling_.top_k : 256, 1, vocab_size);
    std::vector<std::pair<float, int32_t>> top;
    top.reserve(K + 1);
    float kth_min = -1e30f;
    for (int i = 0; i < vocab_size; ++i) {
        const float v = logits[i];
        if (static_cast<int>(top.size()) < K) {
            top.push_back({v, i});
            if (static_cast<int>(top.size()) == K) {
                std::make_heap(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                kth_min = top.front().first;
            }
        } else if (v > kth_min) {
            std::pop_heap(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            top.back() = {v, i};
            std::push_heap(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            kth_min = top.front().first;
        }
    }
    std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

    const float inv_t = 1.0f / std::max(1e-4f, sampling_.temperature);
    const float max_l = top[0].first;
    double sum = 0.0;
    std::vector<double> probs(top.size());
    for (size_t i = 0; i < top.size(); ++i) {
        probs[i] = std::exp(double(top[i].first - max_l) * double(inv_t));
        sum += probs[i];
    }
    const double inv_sum = (sum > 0.0) ? (1.0 / sum) : 1.0;
    double cum = 0.0;
    size_t keep = top.size();
    const double top_p = std::clamp(double(sampling_.top_p), 0.01, 1.0);
    for (size_t i = 0; i < top.size(); ++i) {
        probs[i] *= inv_sum;
        cum += probs[i];
        if (cum >= top_p) { keep = i + 1; break; }
    }
    double r = std::uniform_real_distribution<double>(0.0, cum)(rng_);
    double acc = 0.0;
    for (size_t i = 0; i < keep; ++i) {
        acc += probs[i];
        if (r <= acc) return top[i].second;
    }
    return top[keep - 1].second;
}

// Exact lossless speculative rejection sampling:
//   Accept draft_tok w.p. min(1, P(draft_tok)/Q(draft_tok)); otherwise sample
//   from the residual norm(max(0, P - Q)). q_n == 0 is the deterministic
//   drafter Q(draft_tok) = 1 (original behavior — identical RNG stream).
void UkaEngine::sample_verify_step(const float* d_logits, int vocab_size, int32_t draft_tok,
                                   const int32_t* q_toks, const double* q_probs, int q_n,
                                   bool& out_accepted, int32_t& out_tok, hipStream_t ps) {
    // Greedy verify: penalized GPU argmax (ban mask + repeat-penalty histogram) — no D2H.
    const float rp = sampling_.repeat_penalty;
    const bool penalize = (rp > 1.0f) || (ban_penalty_ != 0.0f);
    if (s_next_tok_ && sampling_.temperature <= 0.0f && (!penalize || d_tok_hist_)) {
        hist_flush(ps);
        const float* logits_in = d_logits;
        if (penalize) {
            kernels::launch_apply_logit_bias(d_logits, d_pen_logits_, vocab_size,
                                             d_ban_mask_, ban_penalty_,
                                             (rp > 1.0f) ? d_tok_hist_ : nullptr, rp, ps);
            logits_in = d_pen_logits_;
        }
        kernels::launch_gpu_argmax_fast(logits_in, dev0_ptr(s_next_tok_), vocab_size, ps);
        hipStreamSynchronize(ps);
        out_tok = *s_next_tok_;
        out_accepted = (out_tok == draft_tok);
        return;
    }
    if (!h_sample_logits_) {
        hipHostMalloc(&h_sample_logits_, size_t(vocab_size) * sizeof(float), hipHostMallocDefault);
    }
    hipMemcpyAsync(h_sample_logits_, d_logits, size_t(vocab_size) * sizeof(float), hipMemcpyDeviceToHost, ps);
    hipStreamSynchronize(ps);

    float* logits = h_sample_logits_;
    if (!h_ban_mask_.empty() && static_cast<int>(h_ban_mask_.size()) == vocab_size && ban_penalty_ != 0.0f) {
        const bool hard = std::isinf(ban_penalty_);
        for (int i = 0; i < vocab_size; ++i) {
            if (h_ban_mask_[i]) logits[i] = hard ? -1e30f : (logits[i] + ban_penalty_);
        }
    }
    if (sampling_.repeat_penalty > 1.0f && !cached_tokens_.empty()) {
        const size_t n = cached_tokens_.size();
        const size_t beg = (n > 128) ? (n - 128) : 0;
        const float rp = sampling_.repeat_penalty;
        for (size_t i = beg; i < n; ++i) {
            const int32_t tid = cached_tokens_[i];
            if (tid >= 0 && tid < vocab_size) {
                logits[tid] = (logits[tid] > 0.0f) ? (logits[tid] / rp) : (logits[tid] * rp);
            }
        }
    }

    if (sampling_.temperature <= 0.0f) {
        int32_t best = 0;
        float best_v = logits[0];
        for (int i = 1; i < vocab_size; ++i) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        out_accepted = (best == draft_tok);
        out_tok = best;
        return;
    }

    // Stochastic verify: shared pure-host primitives (identical top-K ->
    // softmax -> top-P -> renormalize pipeline and RNG draw layout to the
    // previous inline implementation for the q_n == 0 deterministic case).
    spec::Dist p;
    spec::target_dist(logits, vocab_size, sampling_.temperature,
                      sampling_.top_k, sampling_.top_p, p);
    const spec::Verdict v = spec::verify_token(
        p.toks.data(), p.probs.data(), static_cast<int>(p.toks.size()),
        draft_tok, q_toks, q_probs, q_n, rng_);
    out_accepted = v.accepted;
    out_tok = v.token;
}

bool UkaEngine::load_vision(const std::string& mmproj_gguf_path, std::string& err) {
    return vision_.load(mmproj_gguf_path, rt_.primary().id, err);
}

bool UkaEngine::prefill_tokens_cached(const std::vector<int32_t>& full_prompt_ids, int32_t& next_token, int& out_cache_hit_tokens, std::string& err,
                                      const std::vector<VisionInjection>* vis_injs) {
    if (full_prompt_ids.empty()) {
        err = "Empty prompt";
        return false;
    }
    const bool has_vis = (vis_injs && !vis_injs->empty());
    const size_t cached_n = cached_tokens_.size();
    size_t live_hit = 0;
    if (!has_vis && (!ckpt_disk_enabled_ || !ckpt_live_had_vision_) && cached_n > 0 && cached_n == static_cast<size_t>(cur_pos_) &&
        cached_n < full_prompt_ids.size() &&
        std::equal(cached_tokens_.begin(), cached_tokens_.end(), full_prompt_ids.begin())) {
        live_hit = cached_n;
    }
    // RAM checkpoint fallback: restore the stored snapshot with the longest prompt
    // prefix when it beats the live KV state, then prefill only the suffix. An
    // exact prompt match with a recorded next-token hint needs no prefill at all.
    if (!has_vis) {
        size_t ck_hit = 0;
        const bool disk_compatible = ckpt_disk_enabled_ && disk_sampling_compatible();
        const SequenceCheckpoint* ck = ckpt_store_.best_prefix_match_aligned(
            full_prompt_ids, ck_hit, prefill_checkpoint_alignment(), disk_compatible);
        if (disk_compatible) {
            auto disk = ckpt_disk_.best_prefix(full_prompt_ids, std::max(live_hit, ck_hit),
                                               prefill_checkpoint_alignment(), true);
            if (disk) {
                const size_t hit = disk->tokens.size();
                const int32_t hint = disk->next_token_hint;
                disk->disk_origin = true;
                if (restore_checkpoint_state_(*disk, err)) {
                    ckpt_store_.put(std::move(*disk));
                    out_cache_hit_tokens = static_cast<int>(hit);
                    std::fprintf(stderr, "[uka] Restored disk checkpoint: pos=%zu\n", hit);
                    if (hit == full_prompt_ids.size()) {
                        next_token = hint;
                        return true;
                    }
                    std::vector<int32_t> suffix(full_prompt_ids.begin() + hit, full_prompt_ids.end());
                    return prefill_tokens(suffix, next_token, err, nullptr);
                }
                std::fprintf(stderr, "[uka] Disk checkpoint restore failed: %s\n", err.c_str());
                err.clear();
                live_hit = 0; // A failed restore may have overwritten live tensors.
            }
        }
        if (ck && ck_hit > live_hit) {
            const int32_t hint = ck->next_token_hint;
            if (!restore_checkpoint_state_(*ck, err)) return false;
            out_cache_hit_tokens = static_cast<int>(ck_hit);
            if (ck_hit == full_prompt_ids.size()) {
                next_token = hint;
                return true;
            }
            std::vector<int32_t> suffix(full_prompt_ids.begin() + ck_hit, full_prompt_ids.end());
            return prefill_tokens(suffix, next_token, err, nullptr);
        }
    }
    if (live_hit > 0) {
        out_cache_hit_tokens = static_cast<int>(live_hit);
        std::vector<int32_t> suffix(full_prompt_ids.begin() + live_hit, full_prompt_ids.end());
        return prefill_tokens(suffix, next_token, err, nullptr);
    }
    out_cache_hit_tokens = 0;
    reset_state();
    return prefill_tokens(full_prompt_ids, next_token, err, vis_injs);
}

void UkaEngine::compute_ple_ctx(const int32_t ctx[3], float* out_hidden) {
    const auto& cfg = model_.config();
    const int kNgram = static_cast<int>(cfg.ple_ngram_size);
    const int kHeadsPerNgram = static_cast<int>(cfg.ple_heads_per_ngram);
    const int kHeadDim = static_cast<int>(cfg.ple_embd_len);
    const bool q8 = ple_table_type_ == TensorType::Q8_0;
    const size_t kRowBytes = (kHeadDim / 32) * (q8 ? sizeof(BlockQ8_0) : sizeof(BlockIQ4_NL));

    int head_idx = 0;
    for (int n = 2; n <= kNgram; ++n) {
        uint64_t mixed = static_cast<uint64_t>(ctx[0]) * cfg.ple_layer_multipliers[0];
        for (int j = 1; j < n; ++j) {
            mixed ^= static_cast<uint64_t>(ctx[j]) * cfg.ple_layer_multipliers[j];
        }
        for (int g = 0; g < kHeadsPerNgram; ++g, ++head_idx) {
            const uint64_t row = (mixed % cfg.ple_head_vocab_sizes[head_idx]) + cfg.ple_head_offsets[head_idx];
            const uint8_t* src = ple_table_host_ + row * kRowBytes;
            float* dst = out_hidden + head_idx * kHeadDim;
            for (int b = 0; b < kHeadDim / 32; ++b) {
                const uint8_t* blk = src + b * (q8 ? sizeof(BlockQ8_0) : 18);
                uint16_t dbits;
                std::memcpy(&dbits, blk, 2);
                const float d = f16_to_f32_host(dbits);
                const uint8_t* qs = blk + 2;
                if (q8) {
                    for (int j = 0; j < 32; ++j) dst[b * 32 + j] = d * float(int8_t(qs[j]));
                } else {
                    for (int j = 0; j < 16; ++j) {
                        dst[b * 32 + j]      = d * float(kIQ4NLValues[qs[j] & 0x0F]);
                        dst[b * 32 + j + 16] = d * float(kIQ4NLValues[qs[j] >> 4]);
                    }
                }
            }
        }
    }

}

void UkaEngine::compute_ple_host(int32_t token_id, float* out_hidden) {
    compute_ple_host(token_id, out_hidden, ple_prev_);
}

void UkaEngine::compute_ple_host(int32_t token_id, float* out_hidden, int32_t (&prev)[2]) {
    const auto& cfg = model_.config();
    const int kNgram = static_cast<int>(cfg.ple_ngram_size);
    const int32_t eos = static_cast<int32_t>(cfg.ple_eos_token_id);

    int32_t ctx[8] = {};
    ctx[0] = token_id;
    bool cut = false;
    for (int s = 1; s < kNgram; ++s) {
        int32_t t = cut ? -1 : prev[kNgram - 1 - s];
        cut = cut || (t < 0) || (t == eos);
        ctx[s] = cut ? eos : t;
    }
    compute_ple_ctx(ctx, out_hidden);

    // Advance 2-token history (oldest first)
    prev[0] = prev[1];
    prev[1] = token_id;
}

bool UkaEngine::forward_token(int32_t token_id, int32_t& next_token, std::string& err, bool force_m1) {
    return forward_token_impl(token_id, next_token, err, force_m1, true);
}

bool UkaEngine::forward_token_impl(int32_t token_id, int32_t& next_token, std::string& err,
                                   bool force_m1, bool commit_dflash) {
    if (cur_pos_ >= max_seq_) {
        err = "Context limit reached (" + std::to_string(max_seq_) + ")";
        return false;
    }

    const auto& cfg = model_.config();
    const int H = static_cast<int>(cfg.embedding_length);
    const int FFN = static_cast<int>(cfg.expert_ffn_length);
    const int hc = static_cast<int>(cfg.hc_count);
    const int k_used = static_cast<int>(cfg.expert_used_count);
    const int n_layers = static_cast<int>(cfg.block_count);

    hipSetDevice(rt_.primary().id);
    hipStream_t ps = rt_.primary_stream();
    hipStream_t hs = rt_.helper_stream();
    gdn_commit_wait(ps);

    if (expert_aware_) expert_pending_.clear(); // run_exl3_experts refills per layer

    *s_pos_ = cur_pos_;

    if (dfly2_exporter_ || dfly2_ckpt_.loaded) {
        dfly2_dec_tile_cnt_[0] = dfly2_dec_tile_cnt_[1] = dfly2_dec_tile_cnt_[2] = 0;
        // A plain decode refreshes d_mixed_/d_dflash_cap_ — they become the
        // freshest anchor inputs again (verify-retained copies are stale).
        dfly2_anchor_valid_ = false;
    }

    // Precompute PLE embedding on CPU (takes ~5 us) and upload async
    compute_ple_host(token_id, s_ple_emb_host_);
    hipMemcpyAsync(d_ple_emb_, s_ple_emb_host_, H * sizeof(float), hipMemcpyHostToDevice, ps);

    // 1. Token embedding -> R[4, 2560]
    if (exl3_) launch_exl3_embed(static_cast<const uint16_t*>(w_token_embd_.ptr) + size_t(token_id)*H, d_R_, H, hc, ps);
    else if (w_token_embd_.type == TensorType::Q5_K) kernels::launch_embed_q5_k_to_hc(w_token_embd_.ptr, token_id, d_R_, H, hc, ps);
    else kernels::launch_embed_q8_0_to_hc(w_token_embd_.ptr, token_id, d_R_, H, hc, ps);

    const bool prof = (std::getenv("UKA_PROF") != nullptr);
    const bool use_graphs = graphs_ready_;
    const bool gpu_m1 = exl3_ && s_m1_router_history_ && !prof && !expert_aware_ &&
                        (!has_speculator() || force_m1) && !dfly2_exporter_ && !state_dump_enabled();
    const char* m1_graph_env = std::getenv("UKA_M1_DECODE_GRAPH");
    const bool sparse_decode = decode_index_enabled_ && decode_index_valid_ &&
        unsigned(cur_pos_ + 1) > cfg.indexer_top_k;
    const int m1_parity = gdn_parity_ ? 1 : 0;
    const bool m1_graph_eligible = gpu_m1 && use_graphs &&
        (!m1_graph_env || std::strcmp(m1_graph_env, "0") != 0);
    if (m1_graph_eligible && (!m1_decode_capture_attempted_[m1_parity] ||
                              m1_decode_graph_sparse_[m1_parity] != sparse_decode ||
                              m1_decode_graph_dflash_[m1_parity] != (d_dflash_cap_ != nullptr))) {
        build_m1_decode_graphs(sparse_decode);
    }
    const bool m1_graph = m1_graph_eligible && m1_primary_decode_graph_[m1_parity];
    auto now_ms = []() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double t_pre = 0, t_moe_wait = 0, t_lm = 0;
    int total_hot = 0, total_cold = 0;

    auto spin_wait = [](hipStream_t st, hipEvent_t ev) {
        auto status = hipEventRecord(ev, st);
        if (status != hipSuccess) return status;
        while ((status = hipEventQuery(ev)) == hipErrorNotReady) {
            _mm_pause();
        }
        return status;
    };

    // 2. 48 Transformer blocks (36 GDN + 12 QSA, each with Hyper-Connections + Dual-GPU MoE)
    for (int l = 0; !m1_graph && l < n_layers; ++l) {
        const auto& lw = layers_[l];
        double tp0 = prof ? now_ms() : 0.0;

        const bool sparse = sparse_decode && lw.has_indexer && idx_k_cache_[l];
        // Captured pre graphs bake the GDN pool slot at decode_graphs_parity_;
        // after a parity flip GDN layers fall back to direct launches (QSA
        // layers hold no GDN pointers and stay graph-launched).
        const bool gdn_g = lw.is_qsa || gdn_parity_ == decode_graphs_parity_;
        if (device_moe_decode_ && use_graphs && !sparse && gdn_g && decode_layer_graphs_[l]) {
            hipGraphLaunch(decode_layer_graphs_[l], ps);
            total_hot += k_used;
            if (d_dflash_cap_) record_dflash_hidden_tap(l, ps);
            if (prof) { spin_wait(ps, ev_primary_); t_moe_wait += now_ms() - tp0; }
            continue;
        }
        if (use_graphs && !sparse && gdn_g) {
            hipGraphLaunch(pre_graphs_[l], ps);
        } else if (use_graphs && sparse && pre_sparse_graphs_[l] && gdn_g) {
            update_sparse_graph_nodes(l);
            hipGraphLaunch(pre_sparse_graphs_[l], ps);
        } else {
            record_layer_pre(l, ps, sparse, false, nullptr, nullptr, nullptr, nullptr, nullptr, device_moe_decode_);
        }
        if (gpu_m1) {
            if (!run_exl3_m1_gpu(l, err)) return false;
            record_dflash_hidden_tap(l, ps);
            continue;
        }
        if (device_moe_decode_) {
            // Shared expert and routed experts are both stream-ordered after the
            // layer pre-graph. Router ids/weights never leave the device on the
            // critical path, so there is no per-layer host synchronization.
            if (use_graphs) {
                hipGraphLaunch(shared_graphs_[l], ps);
            } else {
                record_layer_shared(l, ps);
            }
            kernels::launch_fused_experts_r9700_device(
                lw.exp_gate_type, lw.exp_up_type, lw.exp_down_type,
                lw.hot_gate_vram, lw.hot_up_vram, lw.hot_down_vram,
                lw.exp_gate_stride, lw.exp_up_stride, lw.exp_down_stride,
                nullptr,
                d_router_ids_, d_router_w_, d_x_q8_1_, d_x_fp16_,
                d_hot_inter_, d_hot_out_, H, FFN, k_used, ps);
            total_hot += k_used;
            kernels::launch_moe_combine_and_gr_write(d_sh_out_, d_hot_out_, dev0_ptr(s_cold_out_),
                                                     true, false, d_inject_, d_R_, H, hc, ps);
            record_dflash_hidden_tap(l, ps);
            if ((dfly2_exporter_ || dfly2_ckpt_.loaded) && sparse) {
                spin_wait(ps, ev_primary_);
                const int slot = dfly2_pair_slot(l);
                if (slot >= 0) {
                    const int tiles = cur_pos_ / 32 + 1;
                    const int top_k = std::min(64, int(cfg.indexer_top_k / 32));
                    const int cnt = std::min(tiles, 40 + top_k);
                    dfly2_dec_tile_cnt_[slot] = cnt;
                    if (hipMemcpy(dfly2_dec_tiles_[slot], d_idx_tiles_,
                                  size_t(cnt) * sizeof(int32_t), hipMemcpyDeviceToHost) != hipSuccess) {
                        err = "DFly2 sparse-tile D2H failed";
                        return false;
                    }
                }
            }
            if (prof) { spin_wait(ps, ev_primary_); t_moe_wait += now_ms() - tp0; }
            continue;
        }
        spin_wait(ps, ev_primary_);
        // DFly2: d_idx_tiles_ holds THIS layer's fresh selection only until
        // the next sparse QSA layer overwrites it — grab paired layers now
        // (export path + host drafter's Index Share both consume these).
        if ((dfly2_exporter_ || dfly2_ckpt_.loaded) && sparse) {
            const int slot = dfly2_pair_slot(l);
            if (slot >= 0) {
                const int tiles = cur_pos_ / 32 + 1;
                const int top_k = std::min(64, int(cfg.indexer_top_k / 32));
                const int cnt = std::min(tiles, 40 + top_k);
                dfly2_dec_tile_cnt_[slot] = cnt;
                if (hipMemcpy(dfly2_dec_tiles_[slot], d_idx_tiles_,
                              size_t(cnt) * sizeof(int32_t), hipMemcpyDeviceToHost) != hipSuccess) {
                    err = "DFly2 sparse-tile D2H failed";
                    return false;
                }
            }
        }
        double tp1 = prof ? now_ms() : 0.0;
        if (prof) t_pre += tp1 - tp0;

        if (exl3_) {
            if (!run_exl3_experts(l, err)) return false;
            if (state_dump_enabled() && dump_layers_enabled()) {
                spin_wait(ps, ev_primary_);
                state_dump_line("R", cur_pos_, l, d_R_, size_t(hc) * H * sizeof(float));
            }
            record_dflash_hidden_tap(l, ps);
            continue;
        }
        // Partition Top-10 into Hot (R9700 VRAM) vs Cold (8060S UMA) using by-value kernarg structs
        // Optional Training-Free Cold Expert Pruning + ASET (UKA_COLD_PRUNE=<ratio>):
        // Keeps top-10 router normalization intact & runs all Hot experts, skipping low-weight Cold experts (< top1_w * ratio).
        static const float cold_prune_ratio = []() {
            const char* e = std::getenv("UKA_COLD_PRUNE");
            return e ? static_cast<float>(std::atof(e)) : 0.0f;
        }();
        float top1_w = 0.0f;
        int top1_idx = 0;
        if (cold_prune_ratio > 0.0f) {
            for (int i = 0; i < k_used; ++i) {
                if (s_router_w_[i] > top1_w) { top1_w = s_router_w_[i]; top1_idx = i; }
            }
        }
        const float cold_thresh = top1_w * cold_prune_ratio;
        kernels::HotExpertsArgs hot_args{};
        kernels::ColdExpertsArgs cold_args{};
        int k_hot = 0, k_cold = 0;
        for (int i = 0; i < k_used; ++i) {
            const int eid = s_router_ids_[i];
            const float w = s_router_w_[i];
            if (eid < 0 || eid >= static_cast<int>(cfg.expert_count)) continue;
            ++expert_counts_[size_t(l) * cfg.expert_count + eid];
            const int slot = lw.hot_slot[eid];
            if (slot >= 0) {
                hot_args.gate[k_hot] = static_cast<const uint8_t*>(lw.hot_gate_vram) + size_t(slot) * lw.exp_gate_stride;
                hot_args.up[k_hot]   = static_cast<const uint8_t*>(lw.hot_up_vram)   + size_t(slot) * lw.exp_up_stride;
                hot_args.down[k_hot] = static_cast<const uint8_t*>(lw.hot_down_vram) + size_t(slot) * lw.exp_down_stride;
                hot_args.w[k_hot]    = w;
                ++k_hot;
            } else {
                if (cold_prune_ratio > 0.0f && i != top1_idx && w < cold_thresh) continue;
                cold_args.ids[k_cold] = eid;
                cold_args.w[k_cold]   = w;
                ++k_cold;
            }
        }
        if (expert_trace_fp_) {
            std::fprintf(expert_trace_fp_, "decode,%d,1,%d,%d,%d,%d,%d,", cur_pos_, l, k_hot, k_cold, k_hot, k_cold);
            for (int i = 0; i < k_used; ++i) {
                std::fprintf(expert_trace_fp_, "%s%d", (i ? ";" : ""), s_router_ids_[i]);
            }
            std::fputc('\n', expert_trace_fp_);
        }

        // Launch 8060S Cold Experts FIRST (runs in parallel with R9700 Shared + Hot Experts!)
        if (k_cold > 0 && rt_.has_helper()) {
            hipSetDevice(rt_.helper().id);
            kernels::launch_fused_cold_moe_generic_q8_1(
                lw.exp_gate_type, lw.cold_gate_base,
                lw.exp_up_type,   lw.cold_up_base,
                lw.exp_down_type, lw.cold_down_base,
                dev1_ptr(s_x_q8_1_), dev1_ptr(s_x_fp16_), cold_args, h8060_inter_, dev1_ptr(s_cold_out_),
                H, FFN, k_cold, hs);
            const uint32_t sync_seq = ++helper_sync_seq_;
            hipStreamWriteValue32(hs, dev1_ptr(s_sync_flag_), sync_seq, 0);
            hipSetDevice(rt_.primary().id);
        }

        // Meanwhile on R9700: Shared Expert (1 HIP Graph launch!) + Hot Experts (hardware sudot4!)
        if (use_graphs) {
            hipGraphLaunch(shared_graphs_[l], ps);
        } else {
            record_layer_shared(l, ps);
        }

        if (k_hot > 0) {
            kernels::launch_fused_experts_r9700_q8_1(
                lw.exp_gate_type, lw.exp_up_type, lw.exp_down_type,
                hot_args, d_x_q8_1_, d_x_fp16_, d_hot_inter_, d_hot_out_,
                H, FFN, k_hot, ps);
        }

        // GPU-to-GPU direct wait for 8060S cold experts (zero CPU spin!)
        if (k_cold > 0 && rt_.has_helper()) {
            hipStreamWaitValue32(ps, dev0_ptr(s_sync_flag_), helper_sync_seq_, hipStreamWaitValueGte);
        }
        total_hot += k_hot; total_cold += k_cold;
        kernels::launch_moe_combine_and_gr_write(d_sh_out_, d_hot_out_, dev0_ptr(s_cold_out_),
                                                 k_hot > 0, k_cold > 0, d_inject_, d_R_, H, hc, ps);
        if (d_dflash_cap_) {
            // Same 5-tap stream-mean capture as the EXL3 branch above — feeds
            // the DFly2 student's tap fusion on non-EXL3 targets.
            const int dslot = dflash2_.tap_slot_for_layer(l);
            if (dslot >= 0) {
                kernels::launch_dflash2_stream_mean(d_R_, d_dflash_cap_, 1, H, dslot, spec_tap_count(), ps);
            }
        }
        if (prof) { spin_wait(ps, ev_primary_); t_moe_wait += now_ms() - tp1; }
    }

    double tp_lm0 = prof ? now_ms() : 0.0;
    // 3. Final HC collapse -> LM Head -> Argmax
    // The fused argmax consumes d_tok_hist_ inside the (possibly graphed) LM
    // head, so the penalty-window update must be staged + flushed BEFORE the
    // launch instead of after it.
    const bool lm_fused = lmhead_decode_fused();
    if (lm_fused) {
        cached_tokens_.push_back(token_id);
        hist_note_appended(cached_tokens_.size() - 1, 1);
        hist_flush(ps);
    }
    if (m1_graph) {
        if (!exl3_status(hipGraphLaunch(m1_primary_decode_graph_[m1_parity], ps), err)) return false;
        if (m1_helper_decode_graph_[m1_parity]) {
            hipSetDevice(rt_.helper().id);
            auto st = hipGraphLaunch(m1_helper_decode_graph_[m1_parity], hs);
            // Keep the primary's phase waits serviced if the helper graph
            // cannot be submitted but its stream can still accept work.
            if (st != hipSuccess) st = record_m1_decode_helper(m1_parity);
            hipSetDevice(rt_.primary().id);
            if (!exl3_status(st, err)) return false;
        }
    } else if (use_graphs && !dfly2_exporter_ && lm_graph_) {
        hipGraphLaunch(lm_graph_, ps);
    } else {
        record_lm_head(ps);
    }
    if (!exl3_status(spin_wait(ps, ev_primary_), err)) return false;
    if (gpu_m1) {
        // The LM-head wait also makes every layer's mapped router IDs visible.
        for (int l = 0; l < n_layers; ++l) {
            const auto* ids = s_m1_router_history_ + size_t(l) * k_used;
            for (int i = 0; i < k_used; ++i) {
                if (ids[i] < 0) {
                    err = "Invalid EXL3 router output at layer " + std::to_string(l);
                    return false;
                }
                ++expert_counts_[size_t(l) * cfg.expert_count + ids[i]];
            }
        }
    }
    if (device_moe_decode_ && !exl3_) {
        // Router IDs were mirrored layer-by-layer into pinned memory by the
        // per-layer graphs. The single LM-head synchronization above is the
        // only host wait needed for the entire token.
        for (int l = 0; l < n_layers; ++l) {
            const auto* ids = s_router_history_ + size_t(l) * 16;
            if (expert_trace_fp_) {
                std::fprintf(expert_trace_fp_, "decode,%d,1,%d,%d,0,%d,0,", cur_pos_, l, k_used, k_used);
                for (int i = 0; i < k_used; ++i) std::fprintf(expert_trace_fp_, "%s%d", (i ? ";" : ""), ids[i]);
                std::fputc('\n', expert_trace_fp_);
            }
            for (int i = 0; i < k_used; ++i) {
                if (ids[i] < 0 || ids[i] >= static_cast<int>(cfg.expert_count)) {
                    err = "Invalid device-dispatched router output at layer " + std::to_string(l);
                    return false;
                }
                ++expert_counts_[size_t(l) * cfg.expert_count + ids[i]];
            }
        }
    }
    if (prof && cur_pos_ == 25) {
        t_lm = now_ms() - tp_lm0;
        double sum = t_pre + t_moe_wait + t_lm;
        std::fprintf(stderr, "\n[uka-prof pos=%d] total=%.2fms | pre=%.2f | moe=%.2f (hot=%d cold=%d hit=%.1f%%) | lm=%.2f\n",
                     cur_pos_, sum, t_pre, t_moe_wait,
                     total_hot, total_cold, 100.0 * total_hot / std::max(1, total_hot + total_cold), t_lm);
        std::fflush(stderr);
    }

    if (!lm_fused) {
        cached_tokens_.push_back(token_id);
        hist_note_appended(cached_tokens_.size() - 1, 1);
    }
    if (suffix_drafter_) suffix_drafter_->append_tokens(&token_id, 1);
    if (commit_dflash && d_dflash_cap_ && dflash2_.is_loaded()) {
        if (!dflash2_.commit_context(d_dflash_cap_, 1, cur_pos_, ps, err)) return false;
    }
    if (!lm_head_record_fused_ && use_host_sampling()) {
        next_token = sample_from_logits(d_logits_, static_cast<int>(tok_.vocab_size()), ps);
    } else {
        next_token = *s_next_tok_;
    }
    if (state_dump_enabled()) {
        state_dump_line("mixed", cur_pos_, -1, d_mixed_, size_t(H) * sizeof(float));
        std::fprintf(stderr, "[sd] pos=%d tok=%d\n", cur_pos_, next_token);
        std::fflush(stderr);
    }
    // DFly2 export: d_mixed_/d_logits_ hold this token's final hidden + logits,
    // paired-layer KV row `cur_pos_` is committed, and sparse tiles were staged
    // during the layer loop.
    if (dfly2_exporter_ &&
        !dfly2_export_decoded_token(token_id, cur_pos_, ps, err)) {
        return false;
    }
    if (expert_aware_ && expert_pending_.any()) {
        expert_tracker_.commit(expert_pending_);
        tok_experts_[token_id] = expert_pending_;
        expert_global_.or_inplace(expert_pending_);
    }
    ++cur_pos_;
    return true;
}

bool UkaEngine::plain_batch_capable() const {
    return exl3_ && kv_int8_ && s_m1_router_history_ && w_output_.matrix.valid() &&
           !dfly2_exporter_ && !expert_aware_ &&
           !state_dump_enabled() && !std::getenv("UKA_PROF");
}

bool UkaEngine::supports_plain_batch() const {
    return plain_batch_capable() && !use_host_sampling();
}

void UkaEngine::free_plain_batch() {
    if (batch_.allocations.empty() && !batch_.host.host_ptr) return;
    hipSetDevice(rt_.primary().id);
    for (auto& slot : batch_slots_) {
        for (void* ptr : slot.allocations) hipFree(ptr);
        slot = SessionSlot{};
    }
    for (void* ptr : batch_.allocations) hipFree(ptr);
    batch_.allocations.clear();
    for (auto& event : batch_.route_ready) {
        if (event) hipEventDestroy(event);
        event = nullptr;
    }
    batch_.cold_mapped.free();
    batch_.host.free();
}

bool UkaEngine::ensure_batch_slot(SessionSlot& slot, std::string& err) {
    if (!slot.layers.empty()) return true;
    const auto& cfg = model_.config();
    const size_t kv = size_t(cfg.head_count_kv) * max_seq_ * cfg.key_length;
    const size_t rec = size_t(cfg.ssm_time_step_rank) * cfg.ssm_state_size * cfg.ssm_state_size;
    SessionSlot pending;
    pending.layers.resize(layers_.size());
    auto alloc = [&](auto*& ptr, size_t count) {
        return alloc_vram(ptr, count, pending.allocations, err) &&
               exl3_status(hipMemsetAsync(ptr, 0, count * sizeof(*ptr), rt_.primary_stream()), err);
    };
    auto allocate = [&] {
        for (size_t l = 0; l < layers_.size(); ++l) {
            auto& state = pending.layers[l];
            if (!layers_[l].is_qsa) {
                if (!alloc(state.gdn_state, rec) ||
                    !alloc(state.gdn_conv, size_t(gdn_width_) * (cfg.ssm_conv_kernel - 1))) return false;
                continue;
            }
            if (!alloc(state.key, kv) || !alloc(state.value, kv) ||
                !alloc(state.key_scale, kv / 32) || !alloc(state.value_scale, kv / 32)) return false;
            if (layers_[l].has_indexer &&
                !alloc(state.index, size_t((max_seq_ + 3) / 4) * cfg.indexer_key_length)) return false;
        }
        return !ple_hist_dev_ || alloc(pending.ple_history, size_t(cfg.embedding_length) * cfg.hc_count * 9);
    };
    if (!allocate()) {
        for (void* ptr : pending.allocations) hipFree(ptr);
        return false;
    }
    slot = std::move(pending);
    return true;
}

bool UkaEngine::reset_batch_slot(std::size_t slot_id, std::string& err) {
    if (slot_id >= batch_slots_.size()) {
        err = "Invalid plain batch slot";
        return false;
    }
    auto& slot = batch_slots_[slot_id];
    if (slot.allocations.empty()) return true;
    if (!exl3_status(hipSetDevice(rt_.primary().id), err)) return false;
    slot.needs_reset = true;
    for (void*& ptr : slot.allocations) {
        if (ptr && !exl3_status(hipFree(ptr), err)) return false;
        ptr = nullptr;
    }
    slot = SessionSlot{};
    return true;
}

bool UkaEngine::seed_batch_slot(std::size_t slot_id, std::string& err) {
    if (!supports_plain_batch() || slot_id >= batch_slots_.size() || cur_pos_ <= 0) {
        err = "Seeding a plain batch slot requires a committed EXL3 sequence and a valid slot";
        return false;
    }
    auto& slot = batch_slots_[slot_id];
    if (!exl3_status(hipSetDevice(rt_.primary().id), err) ||
        !ensure_plain_batch_scratch(err) || !ensure_batch_slot(slot, err)) return false;

    const auto ps = rt_.primary_stream();
    const auto& cfg = model_.config();
    const size_t kv = size_t(cfg.head_count_kv) * max_seq_ * cfg.key_length;
    const size_t rec = size_t(cfg.ssm_time_step_rank) * cfg.ssm_state_size * cfg.ssm_state_size;
    gdn_commit_wait(ps);
    auto copy = [&](auto* dst, const auto* src, size_t count) {
        return exl3_status(hipMemcpyAsync(dst, src, count * sizeof(*dst), hipMemcpyDeviceToDevice, ps), err);
    };
    auto copy_state = [&] {
        for (size_t l = 0; l < layers_.size(); ++l) {
            const auto& state = slot.layers[l];
            if (state.gdn_state) {
                if (!copy(state.gdn_state, gdn_state_base(l), rec) ||
                    !copy(state.gdn_conv, gdn_conv_base(l), size_t(gdn_width_) * (cfg.ssm_conv_kernel - 1))) return false;
                continue;
            }
            if (!copy(state.key, k_cache_q8_[l], kv) || !copy(state.value, v_cache_q8_[l], kv) ||
                !copy(state.key_scale, k_scale_q8_[l], kv / 32) ||
                !copy(state.value_scale, v_scale_q8_[l], kv / 32)) return false;
            if (state.index && !copy(state.index, idx_k_cache_[l],
                                     size_t((max_seq_ + 3) / 4) * cfg.indexer_key_length)) return false;
        }
        return !slot.ple_history ||
               copy(slot.ple_history, ple_hist_dev_, size_t(cfg.embedding_length) * cfg.hc_count * 9);
    };
    slot.needs_reset = true;
    const bool copied = copy_state();
    if (!exl3_status(hipStreamSynchronize(ps), err) || !copied) return false;
    slot.position = cur_pos_;
    slot.ple_prev[0] = ple_prev_[0];
    slot.ple_prev[1] = ple_prev_[1];
    slot.index_valid = decode_index_valid_;
    slot.needs_reset = false;
    return true;
}

bool UkaEngine::ensure_plain_batch_cold(std::string& err) {
    if (std::none_of(layers_.begin(), layers_.end(), [](const auto& lw) { return lw.m1_has_cold; })) return true;
    const auto& cfg = model_.config();
    const int h = cfg.embedding_length, k = cfg.expert_used_count;
    constexpr size_t n = kPlainBatchSlots;
    auto align = [](size_t bytes) { return (bytes + 63) & ~size_t(63); };
    const size_t expert_bytes = align(size_t(k) * sizeof(Exl3Expert));
    const size_t weight_bytes = align(size_t(k) * sizeof(float));
    const size_t count_bytes = align(sizeof(int));
    const size_t activation_bytes = align(size_t(h) * sizeof(__half));
    const size_t stride = expert_bytes + weight_bytes + count_bytes + activation_bytes;
    // Keep the output slab contiguous for one transfer after the layer's cold work.
    const size_t output_bytes = n * size_t(h) * sizeof(__half);
    if (!batch_.cold_mapped.alloc(n * stride + output_bytes, err)) return false;
    auto map = [&](int device, auto& rows) {
        void* mapped = nullptr;
        if (!exl3_status(hipSetDevice(device), err) ||
            !exl3_status(hipHostGetDevicePointer(&mapped, batch_.cold_mapped.host_ptr, 0), err)) return false;
        auto* base = static_cast<uint8_t*>(mapped);
        auto* output = reinterpret_cast<__half*>(base + n * stride);
        for (size_t row = 0; row < n; ++row) {
            auto* p = base + row * stride;
            rows[row] = {
                reinterpret_cast<Exl3Expert*>(p),
                reinterpret_cast<float*>(p + expert_bytes),
                reinterpret_cast<int*>(p + expert_bytes + weight_bytes),
                reinterpret_cast<__half*>(p + expert_bytes + weight_bytes + count_bytes),
                output + row * h
            };
        }
        return true;
    };
    const bool mapped = map(rt_.primary().id, batch_.cold_primary) &&
                        map(rt_.helper().id, batch_.cold_helper);
    if (!exl3_status(hipSetDevice(rt_.primary().id), err) || !mapped) return false;
    for (auto& event : batch_.route_ready) {
        if (!exl3_status(hipEventCreateWithFlags(&event, hipEventDisableTiming | hipEventReleaseToSystem), err)) return false;
    }
    return true;
}

bool UkaEngine::dispatch_batch_experts(int layer, int row, const float* mixed,
                                       const __half* activation, std::string& err) {
    const auto& cfg = model_.config();
    const auto& lw = layers_[layer];
    const int h = cfg.embedding_length, f = cfg.expert_ffn_length, k = cfg.expert_used_count;
    const auto ps = rt_.primary_stream();
    auto& primary = batch_.cold_primary[row];
    if (!exl3_status(launch_exl3_m1_route(dev0_ptr(s_router_ids_), dev0_ptr(s_router_w_), k, cfg.expert_count,
            lw.m1_hot_slot, lw.m1_experts, d_m1_hot_, d_m1_hot_w_, d_m1_hot_count_,
            lw.m1_has_cold ? primary.experts : dev0_ptr(exl3_cold_args_),
            lw.m1_has_cold ? primary.weights : dev0_ptr(s_cold_w_),
            lw.m1_has_cold ? primary.count : dev0_ptr(s_m1_cold_count_),
            dev0_ptr(s_m1_router_history_) + size_t(layer) * k, ps), err)) return false;
    if (lw.m1_has_cold) {
        const auto hs = rt_.helper_stream();
        kernels::launch_f32_to_fp16(mixed, primary.input, h, ps);
        const auto ready = batch_.route_ready[row];
        if (!exl3_status(hipEventRecord(ready, ps), err)) return false;
        const auto& helper = batch_.cold_helper[row];
        hipSetDevice(rt_.helper().id);
        auto st = hipStreamWaitEvent(hs, ready, 0);
        if (st == hipSuccess) {
            st = launch_exl3_m1_experts(helper.experts, helper.weights, helper.count, k, h, f,
                reinterpret_cast<const _Float16*>(helper.input), reinterpret_cast<_Float16*>(h8060_inter_),
                reinterpret_cast<_Float16*>(helper.output), hs);
        }
        hipSetDevice(rt_.primary().id);
        if (!exl3_status(st, err)) return false;
    }
    if (!exl3_status(launch_exl3_m1_experts(d_m1_hot_, d_m1_hot_w_, d_m1_hot_count_, k, h, f,
            reinterpret_cast<const _Float16*>(activation), reinterpret_cast<_Float16*>(d_hot_inter_),
            reinterpret_cast<_Float16*>(batch_.hot + row * h), ps), err)) return false;
    return exl3_status(hipMemcpyAsync(batch_.flags + row, d_m1_hot_count_ + 1, sizeof(int),
                                     hipMemcpyDeviceToDevice, ps), err);
}

bool UkaEngine::ensure_plain_batch_scratch(std::string& err) {
    if (batch_.host.host_ptr) return true;
    const auto& cfg = model_.config();
    constexpr size_t n = kPlainBatchSlots;
    const size_t h = cfg.embedding_length, f = cfg.expert_ffn_length, hc = cfg.hc_count;
    const size_t attn_inner = std::max<size_t>(cfg.ssm_inner_size, size_t(cfg.head_count) * cfg.key_length);
    const size_t query = size_t(cfg.head_count) * 2 * cfg.key_length;
    const size_t kv = size_t(cfg.head_count_kv) * cfg.key_length;
    auto alloc = [&](auto*& ptr, size_t count) { return alloc_vram(ptr, count, batch_.allocations, err); };
    if (alloc(batch_.positions, n) && alloc(batch_.predictions, n) &&
        alloc(batch_.residual, n * h * hc) && alloc(batch_.ple, n * h) &&
        alloc(batch_.mixed, n * h) && alloc(batch_.inject, n * hc) &&
        alloc(batch_.input, n * std::max({h, f, attn_inner})) &&
        alloc(batch_.hot, n * h) && alloc(batch_.cold, n * h) && alloc(batch_.flags, n) &&
        alloc(batch_.gate, n * f) && alloc(batch_.up, n * f) && alloc(batch_.shared_out, n * h) &&
        alloc(batch_.attention[0], n * std::max<size_t>(gdn_width_, query)) &&
        alloc(batch_.attention[1], n * std::max<size_t>(cfg.ssm_inner_size, kv)) &&
        alloc(batch_.attention[2], n * kv) &&
        alloc(batch_.ple_key, n * h * hc) && alloc(batch_.ple_value, n * h) &&
        alloc(batch_.norm, n * hc * h) && alloc(batch_.low_rank, n * cfg.hc_low_rank) &&
        alloc(batch_.gates, n * hc * h) && alloc(batch_.block_out, n * h) &&
        alloc(batch_.router, n * cfg.expert_count) &&
        batch_.host.alloc(n * (sizeof(int32_t) + h * sizeof(float)), err) &&
        ensure_plain_batch_cold(err)) return true;
    free_plain_batch();
    return false;
}

void UkaEngine::record_hc_batch(const DeviceTensor& norm, const DeviceTensor& down,
                                const DeviceTensor& up, const DeviceTensor& inject,
                                int rows, hipStream_t ps) {
    const auto& cfg = model_.config();
    const int h = cfg.embedding_length, hc = cfg.hc_count, rank = cfg.hc_low_rank;
    const int r = h * hc;
    kernels::launch_rms_norm_grouped(batch_.residual, static_cast<const float*>(norm.ptr),
                                    batch_.norm, h, rows * hc, hc, cfg.rms_eps, ps);
    kernels::launch_gemv_batch(down.type, down.ptr, batch_.norm, batch_.low_rank, rank, r, rows, ps);
    kernels::launch_gr_down_silu_batch(batch_.low_rank, rows, rank, hc, ps);
    kernels::launch_gemv_batch(up.type, up.ptr, batch_.low_rank, batch_.gates, r, rank, rows, ps);
    kernels::launch_gr_pre_gated_batch(batch_.norm, batch_.gates, batch_.mixed, rows, h, hc, ps);
    kernels::launch_gemv_batch(inject.type, inject.ptr, batch_.norm, batch_.inject, hc, r, rows, ps);
}

bool UkaEngine::forward_batch_plain(const std::vector<BatchReq>& requests,
                                    std::vector<int32_t>& next_tokens, std::string& err) {
    if (!supports_plain_batch()) {
        err = "Plain batch requires EXL3, INT8 KV and unpenalized greedy decode with the GPU router";
        return false;
    }
    std::array<int, kPlainBatchSlots> positions{};
    for (size_t i = 0; i < positions.size(); ++i) {
        positions[i] = batch_slots_[i].needs_reset ? max_seq_ : batch_slots_[i].position;
    }
    if (!valid_plain_batch(requests, positions, max_seq_, tok_.vocab_size())) {
        err = "Invalid plain batch request or slot requires reset";
        return false;
    }

    const auto ps = rt_.primary_stream();
    if (!exl3_status(hipSetDevice(rt_.primary().id), err) ||
        !ensure_plain_batch_scratch(err)) return false;
    for (const auto& req : requests) {
        if (!ensure_batch_slot(batch_slots_[req.slot], err)) return false;
    }
    const auto& cfg = model_.config();
    const int h = cfg.embedding_length, hc = cfg.hc_count, f = cfg.expert_ffn_length;
    const size_t r = size_t(h) * hc;
    const int n = static_cast<int>(requests.size());
    auto* host_pos = static_cast<int32_t*>(batch_.host.host_ptr);
    auto* host_ple = reinterpret_cast<float*>(host_pos + kPlainBatchSlots);

    auto copy = [&](auto* dst, const auto* src, size_t count, hipMemcpyKind kind = hipMemcpyDeviceToDevice) {
        return exl3_status(hipMemcpyAsync(dst, src, count * sizeof(*dst), kind, ps), err);
    };
    for (int row = 0; row < n; ++row) {
        const auto& req = requests[row];
        auto& slot = batch_slots_[req.slot];
        // A failed submission may have partially advanced GPU state.
        slot.needs_reset = true;
        host_pos[row] = slot.position;
        compute_ple_host(req.token_id, host_ple + row * h, slot.ple_prev);
    }
    auto run = [&] {
        if (!copy(batch_.positions, host_pos, n, hipMemcpyHostToDevice) ||
            !copy(batch_.ple, host_ple, n * h, hipMemcpyHostToDevice)) return false;
        for (int row = 0; row < n; ++row) {
            launch_exl3_embed(static_cast<const uint16_t*>(w_token_embd_.ptr) +
                                  size_t(requests[row].token_id) * h,
                              batch_.residual + row * r, h, hc, ps);
        }
        for (int l = 0; l < static_cast<int>(layers_.size()); ++l) {
            const auto& lw = layers_[l];
            const auto& gate = lw.ffn_gate_shexp.matrix;
            const auto& up = lw.ffn_up_shexp.matrix;
            const auto& down = lw.ffn_down_shexp.matrix;
            const bool share = n > 1 && gate.valid() && up.valid() && down.valid();
            const auto& attn_q = lw.is_qsa ? lw.attn_q.matrix : lw.attn_qkv.matrix;
            const auto& attn_k = lw.is_qsa ? lw.attn_k.matrix : lw.attn_gate.matrix;
            const auto& attn_v = lw.attn_v.matrix;
            const bool share_attn = n > 1 && attn_q.valid() && attn_k.valid() &&
                                    (!lw.is_qsa || attn_v.valid());
            const auto& attn_out = lw.is_qsa ? lw.attn_output.matrix : lw.ssm_out.matrix;
            const bool share_hc = share && share_attn && attn_out.valid() &&
                lw.hc_attn_down.type == TensorType::BF16 && lw.hc_attn_up.type == TensorType::BF16 &&
                lw.hc_attn_inject.type == TensorType::F32 &&
                lw.hc_ffn_down.type == TensorType::BF16 && lw.hc_ffn_up.type == TensorType::BF16 &&
                lw.hc_ffn_inject.type == TensorType::F32 && lw.ffn_gate_inp.type == TensorType::F32;
            // Rows share weights but keep their token positions and recurrent state.
            // Finish this layer for all active slots before advancing any slot.
            auto* input = reinterpret_cast<_Float16*>(batch_.input);
            auto project_rows = [&](const Exl3Matrix& weights, float* output) {
                return exl3_status(launch_exl3_gemv_f16(weights, input, output, input, n, ps), err);
            };
            if (share_attn) {
                const bool share_ple = lw.has_ple && lw.ple_key.type == TensorType::BF16 &&
                                       lw.ple_value.type == TensorType::BF16;
                if (share_ple) {
                    kernels::launch_gemv_batch(lw.ple_key.type, lw.ple_key.ptr, batch_.ple,
                        batch_.ple_key, static_cast<int>(r), h, n, ps);
                    kernels::launch_gemv_batch(lw.ple_value.type, lw.ple_value.ptr, batch_.ple,
                        batch_.ple_value, h, h, n, ps);
                }
                for (int row = 0; row < n; ++row) {
                    const auto& slot = batch_slots_[requests[row].slot];
                    record_attention_input(l, ps, batch_.residual + row * r, batch_.ple + row * h,
                        slot.ple_history, share_ple ? batch_.ple_key + row * r : nullptr,
                        share_ple ? batch_.ple_value + row * h : nullptr, share_hc);
                    if (!share_hc &&
                        (!copy(batch_.inject + row * hc, d_inject_, hc) ||
                         !copy(batch_.mixed + row * h, d_mixed_, h))) return false;
                }
                if (share_hc) record_hc_batch(lw.hc_attn_norm, lw.hc_attn_down, lw.hc_attn_up,
                                               lw.hc_attn_inject, n, ps);
                kernels::launch_f32_to_fp16(batch_.mixed, batch_.input, n * h, ps);
                if (!project_rows(attn_q, batch_.attention[0]) ||
                    !project_rows(attn_k, batch_.attention[1]) ||
                    (lw.is_qsa && !project_rows(attn_v, batch_.attention[2]))) return false;
            }

            auto attention = [&](int row, bool defer_projection) {
                const auto& slot = batch_slots_[requests[row].slot];
                const bool sparse = decode_index_enabled_ && slot.index_valid && lw.has_indexer &&
                                    unsigned(slot.position + 1) > cfg.indexer_top_k;
                const AttentionInputs projected{
                    batch_.mixed + row * h,
                    batch_.attention[0] + row * attn_q.rows,
                    batch_.attention[1] + row * attn_k.rows,
                    lw.is_qsa ? batch_.attention[2] + row * attn_v.rows : nullptr,
                    batch_.inject + row * hc
                };
                auto* residual = batch_.residual + row * r;
                if (defer_projection) {
                    record_attention(l, ps, sparse, true, &slot, batch_.positions + row, &projected, true);
                    kernels::launch_f32_to_fp16(lw.is_qsa ? d_attn_out_ : d_y_,
                        batch_.input + row * attn_out.cols, attn_out.cols, ps);
                } else {
                    record_layer_pre(l, ps, sparse, true, &slot, batch_.positions + row,
                                     residual, batch_.ple + row * h, share_attn ? &projected : nullptr);
                }
            };
            if (share_hc) {
                for (int row = 0; row < n; ++row) {
                    attention(row, true);
                }
                if (!project_rows(attn_out, batch_.block_out)) return false;
                kernels::launch_gr_write_batch(batch_.residual, batch_.block_out, batch_.inject, n, h, hc, ps);
                record_hc_batch(lw.hc_ffn_norm, lw.hc_ffn_down, lw.hc_ffn_up, lw.hc_ffn_inject, n, ps);
                kernels::launch_gemv_batch(lw.ffn_gate_inp.type, lw.ffn_gate_inp.ptr, batch_.mixed,
                    batch_.router, cfg.expert_count, h, n, ps);
            }

            if (share_hc) kernels::launch_f32_to_fp16(batch_.mixed, batch_.input, n * h, ps);
            for (int row = 0; row < n; ++row) {
                if (share_hc) {
                    record_router(l, ps, true, true, batch_.router + row * cfg.expert_count);
                } else {
                    attention(row, false);
                }
                if (!share) {
                    if (!run_exl3_m1_gpu(l, err, batch_.residual + row * r)) return false;
                    continue;
                }
                if (!share_hc &&
                    (!copy(batch_.mixed + row * h, d_mixed_, h) ||
                     !copy(batch_.inject + row * hc, d_inject_, hc) ||
                     !copy(batch_.input + row * h, d_x_fp16_, h))) return false;
                if (!dispatch_batch_experts(l, row, batch_.mixed + row * h,
                                            batch_.input + row * h, err)) return false;
            }
            if (!share) continue;

            // Each helper row owns its mailbox until the layer-wide wait.
            // Shared expert work can run on the primary while the helper drains.
            if (lw.m1_has_cold) {
                hipSetDevice(rt_.helper().id);
                const auto status = hipEventRecord(ev_helper_, rt_.helper_stream());
                hipSetDevice(rt_.primary().id);
                if (!exl3_status(status, err)) return false;
            }
            // The split count and per-row reductions match single-token EXL3 GEMV.
            if (!project_rows(gate, batch_.gate) || !project_rows(up, batch_.up)) return false;
            kernels::launch_swiglu(batch_.gate, batch_.up, batch_.gate, n * f, ps);
            kernels::launch_f32_to_fp16(batch_.gate, batch_.input, n * f, ps);
            if (!project_rows(down, batch_.shared_out)) return false;
            for (int row = 0; row < n; ++row) {
                kernels::launch_shared_gate_scale(batch_.mixed + row * h,
                    static_cast<const float*>(lw.ffn_gate_inp_shexp.ptr), batch_.shared_out + row * h, h, ps);
            }
            if (lw.m1_has_cold &&
                (!exl3_status(hipStreamWaitEvent(ps, ev_helper_, 0), err) ||
                 !copy(batch_.cold, batch_.cold_primary[0].output, n * h))) return false;
            kernels::launch_moe_combine_and_gr_write_batch(batch_.shared_out, batch_.hot, batch_.cold,
                batch_.flags, batch_.inject, batch_.residual, n, h, hc, ps);
        }
        for (int row = 0; row < n; ++row) {
            record_final_hc(ps, batch_.residual + row * r);
            kernels::launch_f32_to_fp16(d_mixed_, batch_.input + row * h, h, ps);
        }
        const auto* input = reinterpret_cast<const _Float16*>(batch_.input);
        const auto status = lmhead_decode_fused()
            ? launch_exl3_lmhead_argmax(w_output_.matrix, input, n, d_ban_mask_, ban_penalty_,
                                      nullptr, 1.0f, batch_.predictions, ps)
            : hipErrorNotSupported;
        if (status == hipErrorNotSupported) {
            for (int row = 0; row < n; ++row) {
                if (!exl3_status(launch_exl3_gemv_f16(w_output_.matrix, input + row * h, d_logits_,
                        reinterpret_cast<_Float16*>(exl3_input_), 1, ps), err)) return false;
                kernels::launch_argmax_f32(d_logits_, static_cast<int>(tok_.vocab_size()),
                    batch_.predictions + row, ps, d_ban_mask_, ban_penalty_);
            }
        } else if (!exl3_status(status, err)) {
            return false;
        }
        return copy(host_pos, batch_.predictions, n, hipMemcpyDeviceToHost) &&
               exl3_status(hipStreamSynchronize(ps), err);
    };
    if (!run()) {
        hipStreamSynchronize(ps);
        if (rt_.has_helper()) hipStreamSynchronize(rt_.helper_stream());
        return false;
    }
    next_tokens.assign(host_pos, host_pos + n);
    for (const auto& req : requests) {
        auto& slot = batch_slots_[req.slot];
        slot.needs_reset = false;
        ++slot.position;
    }
    return true;
}

void UkaEngine::free_prefill_cold_copy() {
    if (!pf_cold_copy_stream_) return;
    hipStreamSynchronize(pf_cold_copy_stream_);
    hipStreamDestroy(pf_cold_copy_stream_);
    pf_cold_copy_stream_ = nullptr;
    for (int g = 0; g < kMaxPrefillCascadeChunks; ++g) {
        hipEventDestroy(pf_ev_copy_ready_[g]);
        hipEventDestroy(pf_ev_copy_done_[g]);
        pf_ev_copy_ready_[g] = pf_ev_copy_done_[g] = nullptr;
    }
}

void UkaEngine::free_prefill_scratch() {
    PfScratch& S = pf_scr_;
    if (rt_.primary().id >= 0) {
        hipSetDevice(rt_.primary().id);
        free_prefill_cold_copy();
        for (void* p : S.vram) hipFree(p);
    }
    if (rt_.has_helper() && rt_.helper().id >= 0) {
        hipSetDevice(rt_.helper().id);
        if (S.c_inter) hipFree(S.c_inter);
        if (S.c_out_f32) hipFree(S.c_out_f32);
        if (rt_.primary().id >= 0) hipSetDevice(rt_.primary().id);
    }
    S.shared.free();
    S.vram.clear();
    S.max_T = 0;
    S.has_dflash = false;
    S.toks = nullptr;
    S.R = S.xn = S.lo = S.gate_hc = S.mixed = nullptr;
    S.bout = S.inj = nullptr;
    S.qkv = S.h = S.z = S.y = nullptr;
    S.alpha = S.beta = S.ggate = nullptr;
    S.qfull = S.kraw = S.vraw = S.attn = nullptr;
    S.qfp16 = S.xfp16 = nullptr;
    S.ple_emb = S.ple_key = S.ple_qry = S.ple_val = nullptr;
    S.ple_g = S.ple_gated = S.ple_norm = nullptr;
    S.rlogits = S.sh_g = S.sh_u = S.sh_out = nullptr;
    S.hot_inter = S.hot_out = nullptr;
    S.hgate_p = S.hup_p = S.hdown_p = nullptr;
    S.hoff = S.htok = nullptr;
    S.hw = nullptr;
    S.htasks = nullptr;
    S.dflash_cap = nullptr;
    S.pfs_d0 = S.pfs_d1 = nullptr;
    S.c_inter = S.c_out_f32 = nullptr;
    S.exl3_x = S.exl3_xr = S.exl3_xr2 = S.exl3_hh = nullptr;
    S.exl3_hu = S.exl3_qkexp = S.exl3_idx = nullptr;
    S.exl3_perm_x = nullptr;
    S.exl3_perm_out = nullptr;
    S.moe_meta = nullptr;
    S.moe_exp = nullptr;
    if (pf_ev_router_[0]) {
        for (int g = 0; g < kMaxPrefillCascadeChunks; ++g) {
            hipEventDestroy(pf_ev_router_[g]);
            hipEventDestroy(pf_ev_gather_[g]);
            pf_ev_router_[g] = pf_ev_gather_[g] = nullptr;
        }
    }
    if (pf_ev_cold_[0]) {
        if (rt_.has_helper()) hipSetDevice(rt_.helper().id);
        for (int g = 0; g < kMaxPrefillCascadeChunks; ++g) {
            hipEventDestroy(pf_ev_cold_[g]);
            hipEventDestroy(pf_ev_cold2_[g]);
            if (pf_ev_scat_[g]) hipEventDestroy(pf_ev_scat_[g]);
            pf_ev_cold_[g] = pf_ev_cold2_[g] = pf_ev_scat_[g] = nullptr;
        }
        for (int g = 0; g < 2 * kMaxPrefillCascadeChunks; ++g) {
            if (pf_ev_meta_[g][0]) hipEventDestroy(pf_ev_meta_[g][0]);
            if (pf_ev_meta_[g][1]) hipEventDestroy(pf_ev_meta_[g][1]);
            pf_ev_meta_[g][0] = pf_ev_meta_[g][1] = nullptr;
        }
        if (rt_.primary().id >= 0) hipSetDevice(rt_.primary().id);
    }
}

bool UkaEngine::ensure_prefill_scratch(int max_T, std::string& err) {
    constexpr int kWmmaMinM = 8;
    const auto& cfg = model_.config();
    const int H      = static_cast<int>(cfg.embedding_length);
    const int FFN    = static_cast<int>(cfg.expert_ffn_length);
    const int hc     = static_cast<int>(cfg.hc_count);
    const int hc_dim = H * hc;
    const int hc_lr  = static_cast<int>(cfg.hc_low_rank);
    const int k_used = static_cast<int>(cfg.expert_used_count);
    const int n_exp  = static_cast<int>(cfg.expert_count);
    const size_t max_pairs = size_t(max_T) * k_used;
    const size_t max_tasks = max_pairs / kWmmaMinM + n_exp + 16;
    const bool want_dflash = dflash2_.is_loaded();

    PfScratch& S = pf_scr_;
    if (S.max_T >= max_T && (!want_dflash || S.has_dflash)) return true;
    free_prefill_scratch();

    hipSetDevice(rt_.primary().id);
    auto alloc_tmp = [&](auto*& p, size_t cnt) -> bool {
        return alloc_vram(p, cnt, S.vram, err);
    };
    if (!alloc_tmp(S.toks, max_T) ||
        !alloc_tmp(S.R, size_t(max_T) * hc_dim) ||
        !alloc_tmp(S.xn, size_t(max_T) * hc_dim) ||
        !alloc_tmp(S.lo, size_t(max_T) * hc_lr) ||
        !alloc_tmp(S.gate_hc, size_t(max_T) * hc_dim) ||
        !alloc_tmp(S.mixed, size_t(max_T) * H) ||
        !alloc_tmp(S.bout, size_t(max_T) * H) ||
        !alloc_tmp(S.inj, size_t(max_T) * hc) ||
        !alloc_tmp(S.qkv, size_t(max_T) * gdn_width_) ||
        !alloc_tmp(S.h, size_t(max_T) * gdn_width_) ||
        !alloc_tmp(S.z, size_t(max_T) * cfg.ssm_inner_size) ||
        !alloc_tmp(S.y, size_t(max_T) * cfg.ssm_inner_size) ||
        !alloc_tmp(S.alpha, size_t(max_T) * cfg.ssm_time_step_rank) ||
        !alloc_tmp(S.beta, size_t(max_T) * cfg.ssm_time_step_rank) ||
        !alloc_tmp(S.ggate, size_t(max_T) * cfg.ssm_time_step_rank) ||
        !alloc_tmp(S.qfull, size_t(max_T) * cfg.head_count * 2 * cfg.key_length) ||
        !alloc_tmp(S.qfp16, size_t(max_T) * cfg.head_count * cfg.key_length) ||
        !alloc_tmp(S.kraw, size_t(max_T) * cfg.head_count_kv * cfg.key_length) ||
        !alloc_tmp(S.vraw, size_t(max_T) * cfg.head_count_kv * cfg.value_length) ||
        !alloc_tmp(S.attn, size_t(max_T) * cfg.head_count * cfg.value_length) ||
        !alloc_tmp(S.idx_q_raw, size_t(max_T) * cfg.indexer_head_count * cfg.indexer_key_length) ||
        !alloc_tmp(S.idx_k_raw, size_t(max_T) * cfg.indexer_key_length) ||
        !alloc_tmp(S.idx_q_fp16, size_t(max_T) * cfg.indexer_head_count * cfg.indexer_key_length) ||
        !alloc_tmp(S.idx_tile_ids, size_t((max_T + 15) / 16) * kernels::kMaxSparseTiles) ||
        !alloc_tmp(S.idx_tile_cnt, size_t((max_T + 15) / 16)) ||
        !alloc_tmp(S.xfp16, size_t(max_T) * H) ||
        !alloc_tmp(S.ple_emb, size_t(max_T) * H) ||
        !alloc_tmp(S.ple_key, size_t(max_T) * hc_dim) ||
        !alloc_tmp(S.ple_qry, size_t(max_T) * hc_dim) ||
        !alloc_tmp(S.ple_val, size_t(max_T) * H) ||
        !alloc_tmp(S.ple_g, size_t(max_T) * hc) ||
        !alloc_tmp(S.ple_gated, size_t(max_T) * hc_dim) ||
        !alloc_tmp(S.ple_norm, size_t(max_T) * hc_dim) ||
        !alloc_tmp(S.rlogits, size_t(max_T) * n_exp) ||
        !alloc_tmp(S.sh_g, size_t(max_T) * FFN) ||
        !alloc_tmp(S.sh_u, size_t(max_T) * FFN) ||
        !alloc_tmp(S.sh_out, size_t(max_T) * H) ||
        !alloc_tmp(S.hot_inter, max_pairs * FFN) ||
        !alloc_tmp(S.hot_out, size_t(max_T) * H) ||
        !alloc_tmp(S.hgate_p, n_exp) ||
        !alloc_tmp(S.hup_p, n_exp) ||
        !alloc_tmp(S.hdown_p, n_exp) ||
        !alloc_tmp(S.hoff, n_exp + 1) ||
        !alloc_tmp(S.htok, max_pairs) ||
        !alloc_tmp(S.hw, max_pairs) ||
        !alloc_tmp(S.htasks, max_tasks) ||
        (want_dflash && !alloc_tmp(S.dflash_cap, size_t(max_T) * size_t(spec_tap_width(H)))) ||
        (exl3_ && (!alloc_tmp(S.exl3_x, size_t(max_T) * cfg.ssm_inner_size) ||
                   !alloc_tmp(S.exl3_xr, max_pairs * cfg.embedding_length) ||
                   // Second rotated-x scratch for the fused gate+up stage.
                   !alloc_tmp(S.exl3_xr2, max_pairs * cfg.embedding_length) ||
                   !alloc_tmp(S.exl3_hu, max_pairs * cfg.expert_ffn_length) ||
                   !alloc_tmp(S.exl3_hh, max_pairs * cfg.expert_ffn_length) ||
                   !alloc_tmp(S.exl3_qkexp, size_t(max_T) * 3 * cfg.ssm_inner_size) ||
                   !alloc_tmp(S.exl3_idx, size_t(max_T) * (cfg.indexer_head_count + 1) * cfg.indexer_key_length) ||
                   !alloc_tmp(S.exl3_perm_x, max_pairs * cfg.embedding_length) ||
                   !alloc_tmp(S.exl3_perm_out, (max_pairs + size_t(max_T - max_T / 2) * k_used) * cfg.embedding_length) ||
                   // Two parity generations per possible cascade chunk: a
                   // deferred scatter still reads one generation while the
                   // same micro-batch builds next layer's tables (mb*2+parity).
                   !alloc_tmp(S.moe_meta, 2 * size_t(kMaxPrefillCascadeChunks) * size_t(Exl3MoeMeta{
                                  int(max_pairs), max_T,
                                  int(max_pairs) / 16 + n_exp,
                                  n_exp + int(max_pairs) / 64 + 8}.total())) ||
                   !alloc_tmp(S.moe_exp, n_exp) ||
                   !alloc_tmp(S.dev_hot, n_exp) ||
                   !alloc_tmp(S.dev_exp, n_exp) ||
                   !alloc_tmp(S.moe_scratch, n_exp + size_t(max_T) +
                                           17 * n_exp + max_pairs)))) {
        free_prefill_scratch();
        return false;
    }
    // Shared pinned exchange buffer for batched MoE (X_fp16, cold_out_fp16, router ids/weights, cold metadata)
    const size_t pf_shared_bytes = 288 * 1024 * 1024; // ~272 MiB for up to T=4096 chunk
    if (!S.shared.alloc(pf_shared_bytes, err)) { free_prefill_scratch(); return false; }
    hipHostGetDevicePointer(&S.pfs_d0, S.shared.host_ptr, 0);
    if (rt_.has_helper()) {
        hipSetDevice(rt_.helper().id);
        hipHostGetDevicePointer(&S.pfs_d1, S.shared.host_ptr, 0);
        if (hipMalloc(&S.c_inter, max_pairs * FFN * sizeof(float)) != hipSuccess ||
            hipMalloc(&S.c_out_f32, size_t(max_T) * H * sizeof(float)) != hipSuccess) {
            hipSetDevice(rt_.primary().id);
            err = "OOM allocating 8060S chunk scratch";
            free_prefill_scratch();
            return false;
        }
        alloc_fill_memset(S.c_inter, max_pairs * FFN * sizeof(float), "c_inter");
        alloc_fill_memset(S.c_out_f32, size_t(max_T) * H * sizeof(float), "c_out");
        alloc_log(S.c_inter, max_pairs * FFN * sizeof(float), "c_inter");
        alloc_log(S.c_out_f32, size_t(max_T) * H * sizeof(float), "c_out_f32");
        hipSetDevice(rt_.primary().id);
    }
    S.max_T = max_T;
    S.has_dflash = want_dflash;
    return true;
}

bool UkaEngine::warm_prefill_scratch(std::string& err) {
    if (exl3_) return ensure_prefill_scratch(512, err);
    const int kMaxChunk = (max_seq_ <= 65536) ? 4096 : 1024;
    return ensure_prefill_scratch(kMaxChunk, err);
}

bool UkaEngine::prefill_tokens(const std::vector<int32_t>& token_ids, int32_t& next_token, std::string& err,
                               const std::vector<VisionInjection>* vis_injs) {
    if (ckpt_disk_enabled_ && vis_injs && !vis_injs->empty()) ckpt_live_had_vision_ = true;
    if (token_ids.empty()) {
        err = "Empty prompt";
        return false;
    }
    if (exl3_) {
        if (vis_injs && !vis_injs->empty()) { err = "EXL3 requires a text prompt"; return false; }
        if (token_ids.size() > size_t(max_seq_ - cur_pos_)) { err = "Prompt exceeds context"; return false; }
        return prefill_tokens_exl3(token_ids, next_token, err);
    }
    if (token_ids.size() == 1 && (!vis_injs || vis_injs->empty())) {
        return forward_token(token_ids[0], next_token, err);
    }
    if (cur_pos_ + static_cast<int>(token_ids.size()) > max_seq_) {
        err = "Prompt exceeds max_seq (" + std::to_string(max_seq_) + ")";
        return false;
    }

    const auto& cfg = model_.config();
    const int H      = static_cast<int>(cfg.embedding_length);
    const int FFN    = static_cast<int>(cfg.expert_ffn_length);
    const int hc     = static_cast<int>(cfg.hc_count);
    const int hc_dim = H * hc;
    const int hc_lr  = static_cast<int>(cfg.hc_low_rank);
    const int k_used = static_cast<int>(cfg.expert_used_count);
    const int n_exp  = static_cast<int>(cfg.expert_count);
    const int n_layers = static_cast<int>(cfg.block_count);
    const float eps  = cfg.rms_eps;
    const int kMaxChunk = (max_seq_ <= 65536) ? 4096 : 1024;
    constexpr int kWmmaMinM = 8;
    constexpr int kWmmaTaskM = 64;

    const int n_tot = static_cast<int>(token_ids.size());
    const int max_T = std::min(kMaxChunk, n_tot);
    const int abs_end_pos = cur_pos_ + n_tot;

    hipSetDevice(rt_.primary().id);
    hipStream_t ps = rt_.primary_stream();
    hipStream_t hs = rt_.helper_stream();
    gdn_commit_wait(ps);

    // Persistent chunk scratch on R9700 VRAM + pinned shared buffer (~1.7 GiB at T=4096).
    // Allocated once (warm_prefill_scratch at load, else lazily here) and reused across calls;
    // re-allocating per request costs ~10 s.
    if (!ensure_prefill_scratch(max_T, err)) return false;
    PfScratch& S = pf_scr_;
    const size_t max_pairs = size_t(max_T) * k_used;
    const size_t max_tasks = max_pairs / kWmmaMinM + n_exp + 16;

    int32_t* b_toks = S.toks;
    float *b_R = S.R, *b_xn = S.xn, *b_lo = S.lo, *b_gate_hc = S.gate_hc, *b_mixed = S.mixed;
    float *b_bout = S.bout, *b_inj = S.inj;
    float *b_qkv = S.qkv, *b_h = S.h, *b_z = S.z, *b_y = S.y;
    float *b_alpha = S.alpha, *b_beta = S.beta, *b_ggate = S.ggate;
    float *b_qfull = S.qfull, *b_kraw = S.kraw, *b_vraw = S.vraw, *b_attn = S.attn;
    __half *b_qfp16 = S.qfp16, *b_xfp16 = S.xfp16;
    float *b_ple_emb = S.ple_emb, *b_ple_key = S.ple_key, *b_ple_qry = S.ple_qry, *b_ple_val = S.ple_val;
    float *b_ple_g = S.ple_g, *b_ple_gated = S.ple_gated, *b_ple_norm = S.ple_norm;
    float *b_rlogits = S.rlogits, *b_sh_g = S.sh_g, *b_sh_u = S.sh_u, *b_sh_out = S.sh_out;
    float *b_hot_inter = S.hot_inter, *b_hot_out = S.hot_out;
    const void **b_hgate_p = S.hgate_p, **b_hup_p = S.hup_p, **b_hdown_p = S.hdown_p;
    int32_t *b_hoff = S.hoff, *b_htok = S.htok;
    float *b_hw = S.hw;
    kernels::MoeWmmaTask* b_htasks = S.htasks;
    float* b_dflash_cap = S.dflash_cap;
    SharedBuffer& pf_shared = S.shared;
    void *pfs_d0 = S.pfs_d0, *pfs_d1 = S.pfs_d1;
    float *c_inter = S.c_inter, *c_out_f32 = S.c_out_f32;

    uint8_t* psp = static_cast<uint8_t*>(pf_shared.host_ptr);
    auto ptake = [&](size_t bytes) -> void* {
        void* p = psp;
        psp += (bytes + 63) & ~size_t(63);
        return p;
    };
    auto to_d0 = [&](auto* hp) {
        auto off = reinterpret_cast<uintptr_t>(hp) - reinterpret_cast<uintptr_t>(pf_shared.host_ptr);
        return reinterpret_cast<decltype(hp)>(static_cast<uint8_t*>(pfs_d0) + off);
    };
    auto to_d1 = [&](auto* hp) {
        auto off = reinterpret_cast<uintptr_t>(hp) - reinterpret_cast<uintptr_t>(pf_shared.host_ptr);
        return reinterpret_cast<decltype(hp)>(static_cast<uint8_t*>(pfs_d1) + off);
    };

    __half*  sh_x_fp16     = static_cast<__half*>(ptake(size_t(max_T) * H * sizeof(__half)));
    __half*  sh_cold_fp16  = static_cast<__half*>(ptake(size_t(max_T) * H * sizeof(__half)));
    int32_t* sh_rids       = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    float*   sh_rw         = static_cast<float*>(ptake(max_pairs * sizeof(float)));
    const void** sh_cgate  = static_cast<const void**>(ptake(size_t(n_exp) * sizeof(void*)));
    const void** sh_cup    = static_cast<const void**>(ptake(size_t(n_exp) * sizeof(void*)));
    const void** sh_cdown  = static_cast<const void**>(ptake(size_t(n_exp) * sizeof(void*)));
    int32_t* sh_coff       = static_cast<int32_t*>(ptake(size_t(n_exp + 1) * sizeof(int32_t)));
    int32_t* sh_ctok       = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    float*   sh_cw         = static_cast<float*>(ptake(max_pairs * sizeof(float)));
    kernels::MoeWmmaTask* sh_ctasks = static_cast<kernels::MoeWmmaTask*>(ptake(max_tasks * sizeof(kernels::MoeWmmaTask)));
    kernels::MoeWmmaPairTask* sh_cptasks = static_cast<kernels::MoeWmmaPairTask*>(ptake(max_tasks * sizeof(kernels::MoeWmmaPairTask)));
    const void** sh_hgate  = static_cast<const void**>(ptake(size_t(n_exp) * sizeof(void*)));
    const void** sh_hup    = static_cast<const void**>(ptake(size_t(n_exp) * sizeof(void*)));
    const void** sh_hdown  = static_cast<const void**>(ptake(size_t(n_exp) * sizeof(void*)));
    int32_t* sh_hoff       = static_cast<int32_t*>(ptake(size_t(n_exp + 1) * sizeof(int32_t)));
    int32_t* sh_htok       = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    float*   sh_hw         = static_cast<float*>(ptake(max_pairs * sizeof(float)));
    kernels::MoeWmmaTask* sh_htasks = static_cast<kernels::MoeWmmaTask*>(ptake(max_tasks * sizeof(kernels::MoeWmmaTask)));
    float*   sh_ple_host   = static_cast<float*>(ptake(size_t(max_T) * H * sizeof(float)));

    std::vector<std::vector<std::pair<int32_t, float>>> buckets(n_exp);
    std::vector<kernels::MoeWmmaTask> ctails;
    ctails.reserve(n_exp);

    const bool prof = (std::getenv("UKA_PROF") != nullptr);
    auto now_ms = []() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double pf_hc1 = 0, pf_gdn = 0, pf_qsa = 0, pf_hc2_rt = 0, pf_moe_r97 = 0, pf_moe_cold = 0;
    long long pf_cold_pairs = 0, pf_cold_groups = 0, pf_cold_tasks = 0, pf_hot_pairs = 0, pf_hot_groups = 0;
    long long pf_ct_le32 = 0, pf_ct_gt32 = 0, pf_csmall_g = 0, pf_csmall_p = 0, pf_ct_pack = 0;

    // Last-layer MoE pruning: only the final chunk's last row feeds lm_head, so with
    // no drafter (DFlash2/MTP capture all-token hidden states) the last layer's
    // MoE/FFN half is run for that single row only. Attention, KV/GDN state and
    // PLE history updates still run for all T tokens.
    static const bool ll_prune_enabled = []() {
        const char* e = std::getenv("UKA_NO_LAST_LAYER_PRUNE");
        return !(e && e[0] == '1');
    }();
    // DFly2 export needs the true final hidden of every token: last-layer MoE
    // pruning must stay off while exporting.
    const bool ll_prune = ll_prune_enabled && !dflash2_.is_loaded() && !mtp_.is_loaded() && !dfly2_exporter_;

    for (int offset = 0; offset < n_tot; offset += kMaxChunk) {
        const int T = std::min(kMaxChunk, n_tot - offset);
        const int pos0 = cur_pos_;
        if (dfly2_exporter_) for (auto& v : dfly2_tile_segs_) v.clear();

        // DFlash2 Context-KV optimization: only positions >= this floor can
        // survive in the 2048-token ring, so captures/commits below it are dead
        // work (UKA_NO_DFLASH_OPT=1 -> INT32_MIN restores the legacy path).
        const int dflash_win_floor = (b_dflash_cap && dflash2_.opt_enabled())
            ? pos0 + (n_tot - offset) - DFlash2Drafter::kSlidingWindow
            : INT32_MIN;

        // Precompute PLE embeddings for all T tokens on CPU
        for (int t = 0; t < T; ++t) {
            compute_ple_host(token_ids[offset + t], sh_ple_host + size_t(t) * H);
        }
        hipMemcpyAsync(b_ple_emb, sh_ple_host, size_t(T) * H * sizeof(float), hipMemcpyHostToDevice, ps);
        hipMemcpyAsync(b_toks, token_ids.data() + offset, size_t(T) * sizeof(int32_t), hipMemcpyHostToDevice, ps);

        // 1. Batched Embedding -> b_R[T, hc, H]
        if (w_token_embd_.type == TensorType::Q5_K) kernels::launch_embed_q5_k_to_hc_batch(w_token_embd_.ptr, b_toks, b_R, T, H, hc, ps);
        else kernels::launch_embed_q8_0_to_hc_batch(w_token_embd_.ptr, b_toks, b_R, T, H, hc, ps);

        // 1b. Optional Multimodal Vision Embedding Injection at <|image_pad|> positions
        if (vis_injs && !vis_injs->empty()) {
            for (const auto& inj : *vis_injs) {
                const int ov_beg = std::max(offset, inj.start_pos);
                const int ov_end = std::min(offset + T, inj.start_pos + inj.n_tokens);
                if (ov_beg < ov_end) {
                    const int n_ov = ov_end - ov_beg;
                    const int dst_row = ov_beg - offset;
                    const int src_row = ov_beg - inj.start_pos;
                    const float* src_h = inj.embeds.data() + static_cast<size_t>(src_row) * H;
                    // Reuse b_bout [max_T, H] as temporary device staging buffer for visual embeddings!
                    hipMemcpyAsync(b_bout, src_h, static_cast<size_t>(n_ov) * H * sizeof(float), hipMemcpyHostToDevice, ps);
                    kernels::launch_embed_override_hc(b_bout, b_R, dst_row, n_ov, H, hc, ps);
                }
            }
        }

        // 2. 48 Layers (with optional ASAP dual micro-batch A/B pipeline to hide 8060S Cold MoE behind R9700 Attn/GDN!)
        static const bool asap_enabled = []() {
            const char* e = std::getenv("UKA_ASAP_PIPE");
            return !(e && e[0] == '0');
        }();
        const bool use_asap = asap_enabled && rt_.has_helper() && (T >= 64) && !prof;
        const int n_mb = use_asap ? 2 : 1;
        const int mb_T_arr[2]   = { use_asap ? (T / 2) : T, use_asap ? (T - T / 2) : 0 };
        const int mb_off_arr[2] = { 0, mb_T_arr[0] };

        struct PendingCold {
            bool active = false;
            int layer = -1;
            int off = 0;
            int T = 0;
            bool has_cold = false;
        };
        PendingCold pending_cold{};

        auto finish_pending_cold = [&]() {
            if (!pending_cold.active) return;
            const int pl   = pending_cold.layer;
            const int poff = pending_cold.off;
            const int pT   = pending_cold.T;
            float* p_R      = b_R + size_t(poff) * hc_dim;
            float* p_sh_out = b_sh_out + size_t(poff) * H;
            float* p_inj    = b_inj + size_t(poff) * hc;
            if (pending_cold.has_cold) {
                hipStreamSynchronize(hs);
                int8_t* sh_cold_q8 = reinterpret_cast<int8_t*>(sh_cold_fp16) + size_t(poff) * H;
                __half* sh_cold_sc = reinterpret_cast<__half*>(reinterpret_cast<int8_t*>(sh_cold_fp16) + size_t(max_T) * H) + size_t(poff) * (H / 32);
                kernels::launch_q8_32_add_to_fp32(p_sh_out, to_d0(sh_cold_q8), to_d0(sh_cold_sc), pT * H, ps);
            }
            kernels::launch_gr_write_batch(p_R, p_sh_out, p_inj, pT, H, hc, ps);
            if (b_dflash_cap) {
                const int dslot = dflash2_.tap_slot_for_layer(pl);
                if (dslot >= 0) {
                    const int rskip = DFlash2Drafter::window_tail_skip(pT, pos0 + poff, dflash_win_floor);
                    if (rskip < pT) {
                        kernels::launch_dflash2_stream_mean(p_R + size_t(rskip) * hc_dim,
                                                            b_dflash_cap + size_t(poff + rskip) * size_t(spec_tap_width(H)),
                                                            pT - rskip, H, dslot, spec_tap_count(), ps);
                    }
                }
            }
            pending_cold.active = false;
        };

        const bool last_chunk = (offset + T >= n_tot);

        for (int l = 0; l < n_layers; ++l) {
            const auto& lw = layers_[l];
            const bool prune_l = ll_prune && (l == n_layers - 1);

            if (lw.has_ple) {
                // PLE uses sequential ple_hist_dev_ across all T tokens; flush pending cold before modifying b_R
                finish_pending_cold();
                kernels::launch_gemm(lw.ple_key.type,   lw.ple_key.ptr,   b_ple_emb, b_ple_key, T, hc_dim, H, ps);
                kernels::launch_gemm(lw.ple_value.type, lw.ple_value.ptr, b_ple_emb, b_ple_val, T, H,      H, ps);
                kernels::launch_ple_postops_batch(
                    b_R, b_ple_key, b_ple_qry, b_ple_val, b_ple_g, b_ple_gated, b_ple_norm, ple_hist_dev_,
                    static_cast<const float*>(lw.ple_norm_key.ptr),
                    static_cast<const float*>(lw.ple_norm_query.ptr),
                    static_cast<const float*>(lw.ple_norm_conv.ptr),
                    static_cast<const float*>(lw.ple_conv1d.ptr),
                    T, H, hc, eps, ps);
            }

            for (int mb = 0; mb < n_mb; ++mb) {
                const int m_off  = mb_off_arr[mb];
                const int mT     = mb_T_arr[mb];
                const int m_pos0 = pos0 + m_off;
                float* m_R       = b_R + size_t(m_off) * hc_dim;
                float* m_inj     = b_inj + size_t(m_off) * hc;

            double t0 = prof ? now_ms() : 0.0;
            // Half 1: HC read -> GDN or QSA -> HC write
            kernels::launch_rms_norm_grouped(m_R, static_cast<const float*>(lw.hc_attn_norm.ptr), b_xn, H, mT * hc, hc, eps, ps);
            kernels::launch_gemm(lw.hc_attn_down.type,   lw.hc_attn_down.ptr,   b_xn, b_lo,      mT, hc_lr,  hc_dim, ps);
            kernels::launch_gr_down_silu_batch(b_lo, mT, hc_lr, hc, ps);
            kernels::launch_gemm(lw.hc_attn_up.type,     lw.hc_attn_up.ptr,     b_lo, b_gate_hc, mT, hc_dim, hc_lr,  ps);
            kernels::launch_gr_pre_gated_batch(b_xn, b_gate_hc, b_mixed, mT, H, hc, ps);
            kernels::launch_gemm(lw.hc_attn_inject.type, lw.hc_attn_inject.ptr, b_xn, m_inj,     mT, hc,     hc_dim, ps);
            double t1 = 0.0;
            if (prof) { hipStreamSynchronize(ps); t1 = now_ms(); pf_hc1 += t1 - t0; }

            if (lw.is_qsa) {
                const int n_head = static_cast<int>(cfg.head_count);
                const int n_kv   = static_cast<int>(cfg.head_count_kv);
                const int hd     = static_cast<int>(cfg.key_length);
                kernels::launch_gemm(lw.attn_k.type, lw.attn_k.ptr, b_mixed, b_kraw,  mT, n_kv * hd,       H, ps);
                kernels::launch_gemm(lw.attn_v.type, lw.attn_v.ptr, b_mixed, b_vraw,  mT, n_kv * hd,       H, ps);
                if (kv_int8_) {
                    kernels::launch_qsa_k_norm_rope_append_batch_q8(b_kraw, b_vraw, static_cast<const float*>(lw.attn_k_norm.ptr),
                                                                    k_cache_q8_[l], k_scale_q8_[l], v_cache_q8_[l], v_scale_q8_[l],
                                                                    mT, n_kv, hd, static_cast<int>(cfg.rope_dim),
                                                                    m_pos0, max_seq_, cfg.rope_freq_base, eps, ps);
                    kernels::launch_gemm(lw.attn_q.type, lw.attn_q.ptr, b_mixed, b_qfull, mT, n_head * 2 * hd, H, ps);
                    kernels::launch_qsa_q_norm_rope_batch(b_qfull, static_cast<const float*>(lw.attn_q_norm.ptr), b_qfp16,
                                                          mT, n_head, hd, static_cast<int>(cfg.rope_dim), m_pos0, cfg.rope_freq_base, eps, ps);
                    static const bool sparse_enabled = []() {
                        const char* e = std::getenv("UKA_QSA_SPARSE");
                        return !(e && e[0] == '0');
                    }();
                    const bool use_idx = sparse_enabled && lw.has_indexer && idx_k_cache_[l] != nullptr;
                    if (use_idx) {
                        const int idx_hd = static_cast<int>(cfg.indexer_key_length);
                        kernels::launch_gemm(lw.idx_k_proj.type, lw.idx_k_proj.ptr, b_mixed, S.idx_k_raw, mT, idx_hd, H, ps);
                        kernels::launch_qsa_idx_k_norm_rope_pool_batch(
                            S.idx_k_raw, static_cast<const float*>(lw.idx_k_norm.ptr), idx_k_cache_[l],
                            mT, idx_hd, static_cast<int>(cfg.rope_dim), m_pos0, cfg.rope_freq_base, eps, ps);
                    }
                    const int max_kv_chunk = m_pos0 + mT;
                    const int idx_budget   = static_cast<int>(cfg.indexer_top_k);
                    if (use_idx && max_kv_chunk > idx_budget) {
                        const int idx_hd = static_cast<int>(cfg.indexer_key_length);
                        const int idx_nh = static_cast<int>(cfg.indexer_head_count);
                        kernels::launch_gemm(lw.idx_q_proj.type, lw.idx_q_proj.ptr, b_mixed, S.idx_q_raw, mT, idx_nh * idx_hd, H, ps);
                        kernels::launch_qsa_idx_q_norm_rope_batch(
                            S.idx_q_raw, static_cast<const float*>(lw.idx_q_norm.ptr), S.idx_q_fp16,
                            mT, idx_nh, idx_hd, static_cast<int>(cfg.rope_dim), m_pos0, cfg.rope_freq_base, eps, ps);
                        const int top_k_tiles = idx_budget / 32; // 2048 / 32 = 64 tiles
                        kernels::launch_qsa_idx_select_tiles(
                            S.idx_q_fp16, idx_k_cache_[l], S.idx_tile_ids, S.idx_tile_cnt,
                            mT, m_pos0, top_k_tiles, 8, 32, kernels::kMaxSparseTiles, ps);
                        if (dfly2_exporter_) {
                            const int slot = dfly2_pair_slot(l);
                            if (slot >= 0 &&
                                !dfly2_stage_prefill_tiles(slot, m_off, S.idx_tile_ids, S.idx_tile_cnt,
                                                           (mT + 15) / 16, ps, err)) {
                                return false;
                            }
                        }
                        kernels::launch_qsa_prefill_attn_gated_q8_sparse(
                            b_qfp16, b_qfull,
                            k_cache_q8_[l], k_scale_q8_[l], v_cache_q8_[l], v_scale_q8_[l],
                            S.idx_tile_ids, S.idx_tile_cnt, kernels::kMaxSparseTiles,
                            b_attn, mT, n_head, n_kv, hd, m_pos0, max_seq_, 1.0f / std::sqrt(float(hd)), ps);
                    } else {
                        kernels::launch_qsa_prefill_attn_gated_q8(b_qfp16, b_qfull,
                                                                  k_cache_q8_[l], k_scale_q8_[l], v_cache_q8_[l], v_scale_q8_[l],
                                                                  b_attn, mT, n_head, n_kv, hd, m_pos0, max_seq_, 1.0f / std::sqrt(float(hd)), ps);
                    }
                } else {
                    kernels::launch_qsa_k_norm_rope_append_batch(b_kraw, b_vraw, static_cast<const float*>(lw.attn_k_norm.ptr),
                                                                 k_cache_[l], v_cache_[l], mT, n_kv, hd, static_cast<int>(cfg.rope_dim),
                                                                 m_pos0, max_seq_, cfg.rope_freq_base, eps, ps);
                    kernels::launch_gemm(lw.attn_q.type, lw.attn_q.ptr, b_mixed, b_qfull, mT, n_head * 2 * hd, H, ps);
                    kernels::launch_qsa_q_norm_rope_batch(b_qfull, static_cast<const float*>(lw.attn_q_norm.ptr), b_qfp16,
                                                          mT, n_head, hd, static_cast<int>(cfg.rope_dim), m_pos0, cfg.rope_freq_base, eps, ps);
                    kernels::launch_qsa_prefill_attn_gated(b_qfp16, b_qfull, k_cache_[l], v_cache_[l], b_attn,
                                                           mT, n_head, n_kv, hd, m_pos0, max_seq_, 1.0f / std::sqrt(float(hd)), ps);
                }
                kernels::launch_gemm(lw.attn_output.type, lw.attn_output.ptr, b_attn, b_bout, mT, H, n_head * hd, ps);
            } else {
                const int S   = static_cast<int>(cfg.ssm_state_size);
                const int h_k = static_cast<int>(cfg.ssm_group_count);
                const int h_v = static_cast<int>(cfg.ssm_time_step_rank);
                const int V   = static_cast<int>(cfg.ssm_inner_size);
                kernels::launch_gemm(lw.attn_qkv.type,  lw.attn_qkv.ptr,  b_mixed, b_qkv,   mT, gdn_width_, H, ps);
                kernels::launch_gdn_chunk_conv_silu_l2(gdn_conv_base(l), gdn_conv_base(l), b_qkv, static_cast<const float*>(lw.ssm_conv1d.ptr),
                                                       b_h, mT, gdn_width_, h_k, S, eps, ps);
                kernels::launch_gemm(lw.ssm_alpha.type, lw.ssm_alpha.ptr, b_mixed, b_alpha, mT, h_v,   H, ps);
                kernels::launch_gemm(lw.ssm_beta.type,  lw.ssm_beta.ptr,  b_mixed, b_beta,  mT, h_v,   H, ps);
                kernels::launch_gdn_chunk_alpha_beta_gate(b_alpha, static_cast<const float*>(lw.ssm_dt_bias.ptr),
                                                          static_cast<const float*>(lw.ssm_a.ptr), b_beta, b_ggate, mT, h_v, ps);
                kernels::launch_gemm(lw.attn_gate.type, lw.attn_gate.ptr, b_mixed, b_z,     mT, V,     H, ps);
                kernels::launch_gdn_chunk_step_out_norm(gdn_state_base(l), gdn_state_base(l), b_h, b_ggate, b_beta, b_z,
                                                        static_cast<const float*>(lw.ssm_norm.ptr), b_y,
                                                        mT, gdn_width_, h_k, h_v, S, eps, ps);
                kernels::launch_gemm(lw.ssm_out.type,   lw.ssm_out.ptr,   b_y, b_bout,      mT, H,     V, ps);
            }
            kernels::launch_gr_write_batch(m_R, b_bout, m_inj, mT, H, hc, ps);
            double t2 = 0.0;
            if (prof) { hipStreamSynchronize(ps); t2 = now_ms(); (lw.is_qsa ? pf_qsa : pf_gdn) += t2 - t1; }

            // Last-layer MoE pruning: only the final chunk's last row feeds lm_head,
            // so Half 2 runs on that row alone (fT == 1). For earlier chunks the
            // last layer's MoE output is never consumed; skip it entirely (fT == 0).
            const int  fT    = !prune_l ? mT : (last_chunk && mb == n_mb - 1) ? 1 : 0;
            const int  f_off = prune_l ? (m_off + mT - 1) : m_off;
            if (fT == 0) {
                // Still flush the previous micro-batch's pending cold MoE so the next
                // micro-batch's Half 1 (and the next chunk) observe the written rows.
                finish_pending_cold();
                continue;
            }
            float*  f_R      = b_R       + size_t(f_off) * hc_dim;
            float*  f_sh_out = b_sh_out  + size_t(f_off) * H;
            float*  f_inj    = b_inj     + size_t(f_off) * hc;
            __half* f_sh_x   = sh_x_fp16 + size_t(f_off) * H;

            // Half 2: HC read -> Router -> Grouped Dual-GPU MoE -> HC write
            kernels::launch_rms_norm_grouped(f_R, static_cast<const float*>(lw.hc_ffn_norm.ptr), b_xn, H, fT * hc, hc, eps, ps);
            kernels::launch_gemm(lw.hc_ffn_down.type,   lw.hc_ffn_down.ptr,   b_xn, b_lo,      fT, hc_lr,  hc_dim, ps);
            kernels::launch_gr_down_silu_batch(b_lo, fT, hc_lr, hc, ps);
            kernels::launch_gemm(lw.hc_ffn_up.type,     lw.hc_ffn_up.ptr,     b_lo, b_gate_hc, fT, hc_dim, hc_lr,  ps);
            kernels::launch_gr_pre_gated_batch(b_xn, b_gate_hc, b_mixed, fT, H, hc, ps);

            kernels::launch_gemm(lw.ffn_gate_inp.type, lw.ffn_gate_inp.ptr, b_mixed, b_rlogits, fT, n_exp, H, ps);
            kernels::launch_router_top10_batch(b_rlogits, to_d0(sh_rids), to_d0(sh_rw), fT, n_exp, k_used, ps);
            kernels::launch_f32_to_fp16_batch(b_mixed, b_xfp16, fT * H, ps);
            hipMemcpyAsync(f_sh_x, b_xfp16, size_t(fT) * H * sizeof(__half), hipMemcpyDeviceToHost, ps);
            hipStreamSynchronize(ps);
            double t3 = prof ? now_ms() : 0.0;
            if (prof) pf_hc2_rt += t3 - t2;

            // Flush previous micro-batch's 8060S Cold MoE BEFORE overwriting sh_c* metadata!
            finish_pending_cold();

            // Group (tok, weight) pairs by expert ID into Hot (R9700) and Cold (8060S) buckets
            static const float pf_cold_prune = []() {
                const char* e = std::getenv("UKA_COLD_PRUNE");
                return e ? static_cast<float>(std::atof(e)) : 0.0f;
            }();
            for (auto& b : buckets) b.clear();
            for (int t = 0; t < fT; ++t) {
                float top1_w = 0.0f;
                int top1_j = 0;
                if (pf_cold_prune > 0.0f) {
                    for (int j = 0; j < k_used; ++j) {
                        const float w = sh_rw[t * k_used + j];
                        if (w > top1_w) { top1_w = w; top1_j = j; }
                    }
                }
                const float cold_thresh = top1_w * pf_cold_prune;
                for (int j = 0; j < k_used; ++j) {
                    const int eid = sh_rids[t * k_used + j];
                    const float w = sh_rw[t * k_used + j];
                    if (eid >= 0 && eid < n_exp) {
                        ++expert_counts_[size_t(l) * n_exp + eid];
                        if (pf_cold_prune > 0.0f && lw.hot_slot[eid] < 0 && j != top1_j && w < cold_thresh) continue;
                        buckets[eid].push_back({t, w});
                    }
                }
            }

            int n_hot_g = 0, hot_p = 0, n_htasks = 0;
            int n_cold_g = 0, cold_p = 0, n_ctasks = 0, n_cptasks = 0;
            ctails.clear();
            const bool pack_ok = ((lw.exp_gate_type == TensorType::Q4_K || lw.exp_gate_type == TensorType::Q5_K) &&
                                  (lw.exp_up_type   == TensorType::Q4_K || lw.exp_up_type   == TensorType::Q5_K) &&
                                  (lw.exp_down_type == TensorType::Q5_1 || lw.exp_down_type == TensorType::Q8_0));
            sh_hoff[0] = 0;
            sh_coff[0] = 0;
            for (int eid = 0; eid < n_exp; ++eid) {
                if (buckets[eid].empty()) continue;
                const int slot = lw.hot_slot[eid];
                if (slot >= 0) {
                    const int g = n_hot_g;
                    const int beg = hot_p;
                    sh_hgate[g] = static_cast<const uint8_t*>(lw.hot_gate_vram) + size_t(slot) * lw.exp_gate_stride;
                    sh_hup[g]   = static_cast<const uint8_t*>(lw.hot_up_vram)   + size_t(slot) * lw.exp_up_stride;
                    sh_hdown[g] = static_cast<const uint8_t*>(lw.hot_down_vram) + size_t(slot) * lw.exp_down_stride;
                    for (auto [tok, wt] : buckets[eid]) {
                        sh_htok[hot_p] = tok;
                        sh_hw[hot_p]   = wt;
                        ++hot_p;
                    }
                    sh_hoff[++n_hot_g] = hot_p;
                    if (hot_p - beg >= kWmmaMinM) {
                        for (int p0 = beg; p0 < hot_p; p0 += kWmmaTaskM) {
                            sh_htasks[n_htasks++] = {g, p0, std::min(kWmmaTaskM, hot_p - p0)};
                        }
                    }
                } else {
                    const int g = n_cold_g;
                    const int beg = cold_p;
                    sh_cgate[g] = static_cast<const uint8_t*>(lw.cold_gate_base) + size_t(eid) * lw.exp_gate_stride;
                    sh_cup[g]   = static_cast<const uint8_t*>(lw.cold_up_base)   + size_t(eid) * lw.exp_up_stride;
                    sh_cdown[g] = static_cast<const uint8_t*>(lw.cold_down_base) + size_t(eid) * lw.exp_down_stride;
                    for (auto [tok, wt] : buckets[eid]) {
                        sh_ctok[cold_p] = tok;
                        sh_cw[cold_p]   = wt;
                        ++cold_p;
                    }
                    sh_coff[++n_cold_g] = cold_p;
                    if (cold_p - beg >= kWmmaMinM) {
                        for (int p0 = beg; p0 < cold_p; p0 += kWmmaTaskM) {
                            const int m = std::min(kWmmaTaskM, cold_p - p0);
                            if (m <= 32) ++pf_ct_le32; else ++pf_ct_gt32;
                            if (pack_ok && m <= 32) {
                                ctails.push_back({g, p0, m});
                            } else {
                                sh_ctasks[n_ctasks++] = {g, p0, m};
                            }
                        }
                    } else {
                        ++pf_csmall_g; pf_csmall_p += cold_p - beg;
                    }
                }
            }
            // Pack pairs of <=32-row tail tiles: two experts share one 64-row CTA.
            for (size_t i = 0; i + 1 < ctails.size(); i += 2) {
                sh_cptasks[n_cptasks++] = {ctails[i].g, ctails[i].p0, ctails[i].m,
                                           ctails[i + 1].g, ctails[i + 1].p0, ctails[i + 1].m};
            }
            if (ctails.size() & 1) sh_ctasks[n_ctasks++] = ctails.back();
            pf_ct_pack += n_cptasks;
            if (expert_trace_fp_) {
                std::fprintf(expert_trace_fp_, "prefill,%d,%d,%d,%d,%d,%d,%d,", m_pos0, fT, l, hot_p, cold_p, n_hot_g, n_cold_g);
                bool first = true;
                for (int eid = 0; eid < n_exp; ++eid) {
                    if (buckets[eid].empty()) continue;
                    std::fprintf(expert_trace_fp_, "%s%d", (first ? "" : ";"), eid);
                    first = false;
                }
                std::fputc('\n', expert_trace_fp_);
            }

            // Launch 8060S Cold Grouped MoE FIRST (in parallel with R9700!)
            const bool has_cold = (n_cold_g > 0 && rt_.has_helper());
            if (has_cold) {
                hipSetDevice(rt_.helper().id);
                hipMemsetAsync(c_out_f32, 0, size_t(fT) * H * sizeof(float), hs);
                kernels::launch_grouped_moe_experts(
                    lw.exp_gate_type, to_d1(sh_cgate),
                    lw.exp_up_type,   to_d1(sh_cup),
                    lw.exp_down_type, to_d1(sh_cdown),
                    to_d1(sh_coff), to_d1(sh_ctok), to_d1(sh_cw),
                    to_d1(sh_ctasks), n_ctasks, to_d1(sh_cptasks), n_cptasks, kWmmaMinM,
                    to_d1(f_sh_x), c_inter, c_out_f32,
                    n_cold_g, H, FFN, hs);
                int8_t* sh_cold_q8 = reinterpret_cast<int8_t*>(sh_cold_fp16) + size_t(f_off) * H;
                __half* sh_cold_sc = reinterpret_cast<__half*>(reinterpret_cast<int8_t*>(sh_cold_fp16) + size_t(max_T) * H) + size_t(f_off) * (H / 32);
                kernels::launch_f32_to_q8_32_batch(c_out_f32, to_d1(sh_cold_q8), to_d1(sh_cold_sc), fT * H, hs);
                hipSetDevice(rt_.primary().id);
            }

            // Meanwhile on R9700: hc_ffn_inject + Shared Expert + Hot Grouped MoE
            kernels::launch_gemm(lw.hc_ffn_inject.type, lw.hc_ffn_inject.ptr, b_xn, f_inj, fT, hc, hc_dim, ps);
            kernels::launch_gemm(lw.ffn_gate_shexp.type, lw.ffn_gate_shexp.ptr, b_mixed, b_sh_g, fT, FFN, H, ps);
            kernels::launch_gemm(lw.ffn_up_shexp.type,   lw.ffn_up_shexp.ptr,   b_mixed, b_sh_u, fT, FFN, H, ps);
            kernels::launch_swiglu(b_sh_g, b_sh_u, b_sh_g, fT * FFN, ps);
            kernels::launch_gemm(lw.ffn_down_shexp.type, lw.ffn_down_shexp.ptr, b_sh_g, f_sh_out, fT, H, FFN, ps);
            kernels::launch_shared_gate_scale_batch(b_mixed, static_cast<const float*>(lw.ffn_gate_inp_shexp.ptr), f_sh_out, fT, H, ps);

            if (n_hot_g > 0) {
                hipMemcpyAsync(b_hgate_p, sh_hgate, size_t(n_hot_g) * sizeof(void*), hipMemcpyHostToDevice, ps);
                hipMemcpyAsync(b_hup_p,   sh_hup,   size_t(n_hot_g) * sizeof(void*), hipMemcpyHostToDevice, ps);
                hipMemcpyAsync(b_hdown_p, sh_hdown, size_t(n_hot_g) * sizeof(void*), hipMemcpyHostToDevice, ps);
                hipMemcpyAsync(b_hoff,    sh_hoff,  size_t(n_hot_g + 1) * sizeof(int32_t), hipMemcpyHostToDevice, ps);
                hipMemcpyAsync(b_htok,    sh_htok,  size_t(hot_p) * sizeof(int32_t), hipMemcpyHostToDevice, ps);
                hipMemcpyAsync(b_hw,      sh_hw,    size_t(hot_p) * sizeof(float),   hipMemcpyHostToDevice, ps);
                if (n_htasks > 0) {
                    hipMemcpyAsync(b_htasks, sh_htasks, size_t(n_htasks) * sizeof(kernels::MoeWmmaTask), hipMemcpyHostToDevice, ps);
                }
                hipMemsetAsync(b_hot_out, 0, size_t(fT) * H * sizeof(float), ps);
                kernels::launch_grouped_moe_experts(
                    lw.exp_gate_type, b_hgate_p,
                    lw.exp_up_type,   b_hup_p,
                    lw.exp_down_type, b_hdown_p,
                    b_hoff, b_htok, b_hw,
                    b_htasks, n_htasks, nullptr, 0, kWmmaMinM,
                    b_xfp16, b_hot_inter, b_hot_out,
                    n_hot_g, H, FFN, ps);
                kernels::launch_add_fp32_to_fp32(f_sh_out, b_hot_out, fT * H, ps);
            }
            double t4 = 0.0;
            if (prof) { hipStreamSynchronize(ps); t4 = now_ms(); pf_moe_r97 += t4 - t3; pf_cold_pairs += cold_p; pf_cold_groups += n_cold_g; pf_cold_tasks += n_ctasks; pf_hot_pairs += hot_p; pf_hot_groups += n_hot_g; }

            pending_cold = {true, l, f_off, fT, has_cold};
            if (!use_asap) {
                finish_pending_cold();
                if (prof) { hipStreamSynchronize(ps); pf_moe_cold += now_ms() - t4; }
            }
            } // end mb loop
        }
        finish_pending_cold();

        // DFly2 export: b_R now holds every token's final-layer streams for
        // this chunk — write records before the next chunk overwrites scratch.
        if (dfly2_exporter_ &&
            !dfly2_export_range(pos0, token_ids.data() + offset, T, b_R, ps, err)) {
            return false;
        }

        // If DFlash2 is loaded, commit captured 5-layer hidden states within the 2048 sliding window!
        if (dflash2_.is_loaded() && b_dflash_cap) {
            const int remaining_after = n_tot - (offset + T);
            if (remaining_after < DFlash2Drafter::kSlidingWindow) {
                if (!dflash2_.commit_window(b_dflash_cap, T, pos0, dflash_win_floor, ps, err)) {
                    return false;
                }
                if (d_dflash_cap_) {
                    // Preserve the last committed token's 5-tap hidden capture in
                    // the canonical decode buffer; the batched prefill buffer is
                    // scratch and is overwritten by the next chunk/request.
                    hipMemcpyAsync(d_dflash_cap_, b_dflash_cap + size_t(T - 1) * size_t(spec_tap_width(H)),
                                   size_t(spec_tap_width(H)) * sizeof(float), hipMemcpyDeviceToDevice, ps);
                }
            }
        }

        // If MTP is loaded, sync MTP's KV cache on prompt tokens [offset .. offset + T - 1]
        // (for each token t < n_tot - 1, MTP takes (token_ids[t + 1], b_R[t]) at position pos0 + t)
        if (mtp_.is_loaded()) {
            const int sync_end = (offset + T < n_tot) ? T : (T - 1);
            if (sync_end > 0) {
                if (!mtp_.prefill_kv_batch(token_ids.data() + offset + 1, b_R, pos0, sync_end, ps, err)) {
                    return false;
                }
            }
        }

        cur_pos_ += T;
        const size_t hist_base = cached_tokens_.size();
        cached_tokens_.insert(cached_tokens_.end(), token_ids.begin() + offset, token_ids.begin() + offset + T);
        hist_note_appended(hist_base, T);
        if (dfork_.params().jp_graft.enabled)
            dfork_.pmi().add_tokens(token_ids.data() + offset, T);

        if (suffix_drafter_) suffix_drafter_->append_tokens(token_ids.data() + offset, T);
        maybe_save_aligned_prefill_checkpoint(abs_end_pos, vis_injs && !vis_injs->empty());

        // On the final chunk, copy the last token's R[4, H] into d_R_ and run LM Head -> Argmax/Sample!
        if (offset + T >= n_tot) {
            if (prof) {
                double tot = pf_hc1 + pf_gdn + pf_qsa + pf_hc2_rt + pf_moe_r97 + pf_moe_cold;
                std::fprintf(stderr, "[uka-pf-prof T=%d] total=%.1fms | hc1=%.1f | gdn=%.1f | qsa=%.1f | hc2+rt=%.1f | moe_r97=%.1f | moe_cold_wait=%.1f | cold(pairs=%lld,uniq=%lld,tasks=%lld) hot(pairs=%lld,uniq=%lld) | ctask(le32=%lld,gt32=%lld) csmall(g=%lld,p=%lld)\n",
                             n_tot, tot, pf_hc1, pf_gdn, pf_qsa, pf_hc2_rt, pf_moe_r97, pf_moe_cold,
                             pf_cold_pairs, pf_cold_groups, pf_cold_tasks, pf_hot_pairs, pf_hot_groups,
                             pf_ct_le32, pf_ct_gt32, pf_csmall_g, pf_csmall_p);
                std::fprintf(stderr, "[uka-pf-prof2] packed_tasks=%lld\n", pf_ct_pack);
                std::fflush(stderr);
            }
            hipMemcpyAsync(d_R_, b_R + size_t(T - 1) * hc_dim, size_t(hc_dim) * sizeof(float), hipMemcpyDeviceToDevice, ps);
            if (lmhead_decode_fused()) hist_flush(ps); // fused argmax reads d_tok_hist_ inside the lm head
            if (graphs_ready_ && !dfly2_exporter_) {
                hipGraphLaunch(lm_graph_, ps);
            } else {
                record_lm_head(ps);
            }
            hipStreamSynchronize(ps);
            if (!lm_head_record_fused_ && use_host_sampling()) {
                next_token = sample_from_logits(d_logits_, static_cast<int>(tok_.vocab_size()), ps);
            } else {
                next_token = *s_next_tok_;
            }
        }
    }

    return true;
}

// ============================================================================
// EXL3 Batched Prefill (Trellis WMMA GEMMs + grouped dual-GPU MoE)
// ============================================================================

bool UkaEngine::prefill_tokens_exl3(const std::vector<int32_t>& token_ids, int32_t& next_token, std::string& err) {
    const auto& cfg = model_.config();
    const int H        = static_cast<int>(cfg.embedding_length);
    const int FFN      = static_cast<int>(cfg.expert_ffn_length);
    const int hc       = static_cast<int>(cfg.hc_count);
    const int hc_dim   = H * hc;
    const int hc_lr    = static_cast<int>(cfg.hc_low_rank);
    const int k_used   = static_cast<int>(cfg.expert_used_count);
    const int n_exp    = static_cast<int>(cfg.expert_count);
    const int n_layers = static_cast<int>(cfg.block_count);
    const int Sd       = static_cast<int>(cfg.ssm_state_size);
    const int h_k      = static_cast<int>(cfg.ssm_group_count);
    const int h_v      = static_cast<int>(cfg.ssm_time_step_rank);
    const int V        = static_cast<int>(cfg.ssm_inner_size);
    const float eps    = cfg.rms_eps;
    constexpr int kMaxChunk = 512;
    const int n_tot    = static_cast<int>(token_ids.size());
    const int max_T    = std::min(kMaxChunk, n_tot);
    const int abs_end_pos = cur_pos_ + n_tot;
    const int qk       = Sd * h_k;
    const int Cexp     = 3 * V; // expanded per-token GDN layout [q(h_v) | k(h_v) | v(h_v)]

    hipSetDevice(rt_.primary().id);
    hipStream_t ps = rt_.primary_stream();
    hipStream_t hs = rt_.helper_stream();
    gdn_commit_wait(ps);

    if (!ensure_prefill_scratch(max_T, err)) return false;
    PfScratch& S = pf_scr_;
    const size_t max_pairs = size_t(max_T) * k_used;

    float *b_R = S.R, *b_xn = S.xn, *b_lo = S.lo, *b_gate_hc = S.gate_hc, *b_mixed = S.mixed;
    float *b_bout = S.bout, *b_inj = S.inj;
    float *b_qkv = S.qkv, *b_h = S.h, *b_z = S.z, *b_y = S.y;
    float *b_alpha = S.alpha, *b_beta = S.beta, *b_ggate = S.ggate;
    float *b_qfull = S.qfull, *b_kraw = S.kraw, *b_vraw = S.vraw, *b_attn = S.attn;
    __half *b_qfp16 = S.qfp16, *b_xfp16 = S.xfp16;
    float *b_ple_emb = S.ple_emb, *b_ple_key = S.ple_key, *b_ple_qry = S.ple_qry, *b_ple_val = S.ple_val;
    float *b_ple_g = S.ple_g, *b_ple_gated = S.ple_gated, *b_ple_norm = S.ple_norm;
    float *b_rlogits = S.rlogits, *b_sh_g = S.sh_g, *b_sh_u = S.sh_u, *b_sh_out = S.sh_out;
    float *b_hot_inter = S.hot_inter, *b_hot_out = S.hot_out;
    float *b_dflash_cap = S.dflash_cap;
    __half *e_x = S.exl3_x, *e_xr = S.exl3_xr, *e_xr2 = S.exl3_xr2, *e_hh = S.exl3_hh;
    float *e_hu = S.exl3_hu, *e_qkexp = S.exl3_qkexp, *e_idx = S.exl3_idx;
    SharedBuffer& pf_shared = S.shared;
    void *pfs_d0 = S.pfs_d0, *pfs_d1 = S.pfs_d1;

    uint8_t* psp = static_cast<uint8_t*>(pf_shared.host_ptr);
    auto ptake = [&](size_t bytes) -> void* {
        void* p = psp;
        psp += (bytes + 63) & ~size_t(63);
        return p;
    };
    auto to_d0 = [&](auto* hp) {
        auto off = reinterpret_cast<uintptr_t>(hp) - reinterpret_cast<uintptr_t>(pf_shared.host_ptr);
        return reinterpret_cast<decltype(hp)>(static_cast<uint8_t*>(pfs_d0) + off);
    };
    auto to_d1 = [&](auto* hp) {
        auto off = reinterpret_cast<uintptr_t>(hp) - reinterpret_cast<uintptr_t>(pf_shared.host_ptr);
        return reinterpret_cast<decltype(hp)>(static_cast<uint8_t*>(pfs_d1) + off);
    };

    // Pinned exchange layout: expert pairs are gathered into contiguous per-expert
    // slices (cold experts first, hot after) so each routed expert runs one batched
    // GEMM; weighted outputs are scattered back to token rows on the host.
    // The ASAP A/B pipeline double-generates the cold side: mb B's 8060S work
    // runs while mb A's pinned rows are still being consumed, so mb 0 owns
    // region [0, max_pairs) and mb 1 owns [max_pairs, max_pairs + cap_pairs).
    const size_t cap_pairs = size_t(max_T - max_T / 2) * k_used; // larger mb (ceil(T/2))
    float*   sh_ple_host = static_cast<float*>(ptake(size_t(max_T) * H * sizeof(float)));
    __half*  sh_x_fp16   = static_cast<__half*>(ptake(size_t(max_T + kMaxPrefillCascadeChunks) * H * sizeof(__half)));
    int32_t* sh_rids     = static_cast<int32_t*>(ptake(2 * max_pairs * sizeof(int32_t)));
    float*   sh_rw       = static_cast<float*>(ptake(2 * max_pairs * sizeof(float)));
    __half*  sh_perm_x   = static_cast<__half*>(ptake((max_pairs + cap_pairs) * H * sizeof(__half)));
    float*   sh_perm_g   = static_cast<float*>(ptake((max_pairs + cap_pairs) * FFN * sizeof(float)));
    float*   sh_perm_u   = static_cast<float*>(ptake((max_pairs + cap_pairs) * FFN * sizeof(float)));
    __half*  sh_perm_h   = static_cast<__half*>(ptake((max_pairs + cap_pairs) * FFN * sizeof(__half)));
    __half*  sh_xr_c     = static_cast<__half*>(ptake((max_pairs + cap_pairs) * H * sizeof(__half)));
    // Second cold-chunk stream gets its own prep scratch: xr rows are written
    // at stage-dependent strides (H for gate/up, FFN for down), so the two
    // streams cannot share one buffer without colliding.
    __half*  sh_xr_c2    = static_cast<__half*>(ptake((max_pairs + cap_pairs) * H * sizeof(__half)));
    float*   sh_perm_out = static_cast<float*>(ptake((max_pairs + cap_pairs) * H * sizeof(float)));
    // Cascade generation strides can overshoot max_T by at most chunks-1
    // rows (n*ceil(max_T/n)); keep that tiny padding for exchange-local sums.
    float*   sh_moe_out  = static_cast<float*>(ptake(
        size_t(max_T + kMaxPrefillCascadeChunks) * H * sizeof(float)));
    // GPU-MoE metadata staging: [src P | w P | list P | off fT+1 | grp P | path P |
    //   ata 3*capA | bta 3*capB | cpa P | fta 4*capB | cbta 3*capB | ccpa P |
    //   cta 3*capA | cfta 4*capB] with capA = P/16 + n_exp,
    //   capB = n_exp + P/64 + 8 (cold gemm slices emit one task per 64 rows).
    // Two generations: dev1 kernels read the pinned task lists lazily at
    // execution time, so the host may only rewrite generation p after the
    // layer l-2 cold work that consumed it has completed.
    int32_t* sh_meta     = static_cast<int32_t*>(ptake(
        2 * kMaxPrefillCascadeChunks *
        (7 * max_pairs + size_t(max_T) + 1 + 6 * (max_pairs / 16 + n_exp) +
         14 * (n_exp + max_pairs / 64 + 8) + 32) * sizeof(int32_t)));
    Exl3Expert* sh_exp   = static_cast<Exl3Expert*>(ptake(
        2 * kMaxPrefillCascadeChunks * size_t(n_exp) * sizeof(Exl3Expert)));

    // UKA_NO_EXL3_PF_GPU_MOE=1 restores the host gather/scatter prefill path.
    static const bool gpu_moe_enabled = []() {
        const char* e = std::getenv("UKA_NO_EXL3_PF_GPU_MOE");
        return !(e && e[0] == '1');
    }();
    // UKA_EXL3_PF_COLD_LOCAL=0 restores the original pair exchange.
    // Mode 1 reduces cold expert rows on the helper and changes FP32 sum order.
    // Mode 2 (default) stages inputs per token and preserves expert sum order.
    enum class ColdExchange { Legacy, LocalSum, Ordered };
    static const ColdExchange cold_exchange = []() {
        const char* e = std::getenv("UKA_EXL3_PF_COLD_LOCAL");
        if (e && e[0] == '0') return ColdExchange::Legacy;
        if (e && e[0] == '1') return ColdExchange::LocalSum;
        return ColdExchange::Ordered;
    }();
    // On dual GPU, EVICT decode measured faster after the scalar combine.
    // UKA_EXL3_PF_ORDERED_COMBINE=0/1 overrides the mode-specific default.
    static const char* combine_env = std::getenv("UKA_EXL3_PF_ORDERED_COMBINE");
    const bool ordered_combine = combine_env ? combine_env[0] != '0'
                                             : !(tree_evict_ && rt_.has_helper());
    const bool use_cold_copy = ordered_combine && gpu_moe_enabled &&
        cold_exchange == ColdExchange::Ordered && H % 4 == 0 && rt_.has_helper() &&
        rt_.primary().arch.rfind("gfx1201", 0) == 0;
    if (use_cold_copy && !pf_cold_copy_stream_) {
        hipStream_t stream = nullptr;
        hipError_t status = hipStreamCreateWithFlags(&stream, hipStreamNonBlocking);
        for (int g = 0; g < kMaxPrefillCascadeChunks && status == hipSuccess; ++g) {
            status = hipEventCreateWithFlags(&pf_ev_copy_ready_[g], hipEventDisableTiming);
            if (status == hipSuccess)
                status = hipEventCreateWithFlags(&pf_ev_copy_done_[g], hipEventDisableTiming);
        }
        if (!exl3_status(status, err)) {
            for (int g = 0; g < kMaxPrefillCascadeChunks; ++g) {
                if (pf_ev_copy_ready_[g]) hipEventDestroy(pf_ev_copy_ready_[g]);
                if (pf_ev_copy_done_[g]) hipEventDestroy(pf_ev_copy_done_[g]);
                pf_ev_copy_ready_[g] = pf_ev_copy_done_[g] = nullptr;
            }
            if (stream) hipStreamDestroy(stream);
            return false;
        }
        pf_cold_copy_stream_ = stream;
    }
    if (gpu_moe_enabled && !pf_ev_router_[0]) {
        for (int g = 0; g < kMaxPrefillCascadeChunks; ++g) {
            hipEventCreateWithFlags(&pf_ev_router_[g], hipEventDisableTiming);
            hipEventCreateWithFlags(&pf_ev_gather_[g], hipEventDisableTiming);
            // Recorded on ps (dev0); only waited on by dev1 streams.
            hipEventCreateWithFlags(&pf_ev_scat_[g], hipEventDisableTiming);
        }
        if (rt_.has_helper()) {
            hipSetDevice(rt_.helper().id);
            for (int g = 0; g < kMaxPrefillCascadeChunks; ++g) {
                hipEventCreateWithFlags(&pf_ev_cold_[g], hipEventDisableTiming);
                hipEventCreateWithFlags(&pf_ev_cold2_[g], hipEventDisableTiming);
            }
            for (int g = 0; g < 2 * kMaxPrefillCascadeChunks; ++g) {
                hipEventCreateWithFlags(&pf_ev_meta_[g][0], hipEventDisableTiming);
                hipEventCreateWithFlags(&pf_ev_meta_[g][1], hipEventDisableTiming);
            }
            // Peer access measured as a net loss: dev1's P2P stores into dev0
            // run at ~6.8 GB/s vs UMA-local pinned writes, stalling the cold
            // down-stage more than the scatter's pinned read saved.
            pf_p2p_ok_ = false;
            hipSetDevice(rt_.primary().id);
        }
    }

    std::vector<std::vector<std::pair<int32_t, float>>> buckets(n_exp);
    std::vector<std::vector<int32_t>> tok_pairs(max_T);
    std::vector<int32_t> pair_src; pair_src.reserve(max_pairs);
    std::vector<float>   pair_w;   pair_w.reserve(max_pairs);
    struct Slice { int eid, p0, m; };
    std::vector<Slice> hot_slices, cold_slices;
    hot_slices.reserve(n_exp);
    cold_slices.reserve(n_exp);
    std::vector<Slice> cold_psl;  // cold slices kept on per-slice dispatch
    cold_psl.reserve(n_exp);

    // Last-layer MoE pruning: only the final chunk's last row feeds lm_head, so with
    // no drafter the last layer's MoE/FFN half is run for that single row only.
    // Attention, KV/GDN state and PLE history updates still run for all T tokens.
    static const bool ll_prune_enabled = []() {
        const char* e = std::getenv("UKA_NO_LAST_LAYER_PRUNE");
        return !(e && e[0] == '1');
    }();
    // See the GGUF path: teacher export needs the true final hidden per token.
    const bool ll_prune = ll_prune_enabled && !dflash2_.is_loaded() && !mtp_.is_loaded() && !dfly2_exporter_;

    // UKA_PROF: GPU-rate per layer (router-event timestamps) + host-side costs.
    const bool prof = std::getenv("UKA_PROF") != nullptr;
    auto now_ms = []() {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    std::vector<double> pf_rt_ts;
    double pf_host_bucket = 0, pf_host_meta = 0, pf_host_wait = 0;
    long long pf_nA = 0, pf_nB = 0, pf_nC = 0, pf_nF = 0;
    long long pf_nBc = 0, pf_nCc = 0, pf_nCt = 0, pf_nFc = 0;
    double pf_t_bucket = 0, pf_t_meta = 0;
    // Per-layer GPU segment events: half1 -> router -> MoE end.
    std::vector<hipEvent_t> pf_ev_h1, pf_ev_rt, pf_ev_moe;
    std::vector<hipEvent_t> pf_ev_sh, pf_ev_gat, pf_ev_hot;
    std::vector<hipEvent_t> pf_ev_cs, pf_ev_ce;   // cold start/end on hs
    std::vector<hipEvent_t> pf_ev_cgu, pf_ev_csw; // cold: gate+up done, swiglu done
    std::vector<hipEvent_t> pf_ev_gu, pf_ev_sw; // hot: gate+up done, swiglu done
    std::vector<hipEvent_t> pf_ev_cw_start;     // flush point before cold wait
    std::vector<hipEvent_t> pf_ev_cw;           // cold wait done, scatter starts
    std::vector<hipEvent_t> pf_ev_scat_done;    // scatter + residual write done
    auto pf_mark = [&](std::vector<hipEvent_t>& v, hipStream_t st = nullptr) {
        if (!prof) return;
        v.push_back(nullptr);
        hipEventCreateWithFlags(&v.back(), hipEventDefault);
        hipEventRecord(v.back(), st ? st : ps);
    };

    // EXL3 projection: fp32 activations -> fp16 -> Trellis GEMM (GEMV for tiny m).
    auto exl3_gemm = [](const Exl3Matrix& w, const __half* x, float* y, __half* xr, int m,
                        hipStream_t s, bool shared_prefill = false) {
        auto xf = reinterpret_cast<const _Float16*>(x);
        auto xrf = reinterpret_cast<_Float16*>(xr);
        if (m < 8)
            return launch_exl3_gemv_f16(w, xf, y, xrf, m, s);
        if (shared_prefill)
            return launch_exl3_shared_prefill(w, xf, y, xrf, m, s);
        return launch_exl3_gemm_wmma(w, xf, y, xrf, m, s);
    };
    auto exl3_mm = [&](const DeviceTensor& w, const __half* x, float* y, int m,
                       bool shared_prefill = false) -> bool {
        return exl3_status(exl3_gemm(w.matrix, x, y, e_xr, m, ps, shared_prefill), err);
    };

    for (int offset = 0; offset < n_tot; offset += kMaxChunk) {
        const int T = std::min(kMaxChunk, n_tot - offset);
        const int pos0 = cur_pos_;
        if (dfly2_exporter_) for (auto& v : dfly2_tile_segs_) v.clear();

        // DFlash2 Context-KV optimization: only positions >= this floor can
        // survive in the 2048-token ring, so captures/commits below it are dead
        // work (UKA_NO_DFLASH_OPT=1 -> INT32_MIN restores the legacy path).
        const int dflash_win_floor = (b_dflash_cap && dflash2_.opt_enabled())
            ? pos0 + (n_tot - offset) - DFlash2Drafter::kSlidingWindow
            : INT32_MIN;

        // Precompute PLE embeddings for all T tokens on CPU
        for (int t = 0; t < T; ++t) {
            compute_ple_host(token_ids[offset + t], sh_ple_host + size_t(t) * H);
        }
        hipMemcpyAsync(b_ple_emb, sh_ple_host, size_t(T) * H * sizeof(float), hipMemcpyHostToDevice, ps);

        // Batched Embedding -> b_R[T, hc, H] (BF16 row -> FP32 replicated across hc streams)
        for (int t = 0; t < T; ++t) {
            launch_exl3_embed(static_cast<const uint16_t*>(w_token_embd_.ptr) + size_t(token_ids[offset + t]) * H,
                              b_R + size_t(t) * hc_dim, H, hc, ps);
        }

        const bool last_chunk = (offset + T >= n_tot);

        // ASAP dual micro-batch pipeline (ported from the GGUF prefill path):
        // split the chunk into A/B micro-batches and defer each mb's
        // cold-wait + weighted scatter to the other mb's pre-hot point, so
        // the 8060S cold-expert chain overlaps R9700 half1 + hot work instead
        // of serializing behind it. Each mb owns generation mb of the pinned
        // cold exchange buffers and MoE metadata, so dev1 can still be
        // draining mb A's slots while mb B's tables are being built.
        // UKA_NO_EXL3_PF_ASAP=1 restores the single-batch path.
        static const bool asap_enabled = []() {
            const char* e = std::getenv("UKA_NO_EXL3_PF_ASAP");
            return !(e && e[0] == '1');
        }();
        // CASCADE_EP defaults to two chunks. Explicit opt-outs retain the
        // legacy A/B layout. Chunk rows remain contiguous and in token order,
        // preserving the per-token expert sequence for routing and FP32 combine.
        static const int cascade_env = []() {
            return prefill_cascade_env_chunks(std::getenv("UKA_PF_CASCADE_CHUNKS"));
        }();
        const bool use_asap = asap_enabled && gpu_moe_enabled &&
                              rt_.has_helper() && T >= 64 && cascade_env != 1;
        const bool use_cascade = use_asap && cascade_env >= 2 &&
                                 prefill_cascade_shape_safe(T, cascade_env);
        const int n_mb = !use_asap ? 1 : (use_cascade ? cascade_env : 2);
        int mb_T[kMaxPrefillCascadeChunks] = {};
        int mb_base[kMaxPrefillCascadeChunks] = {};
        if (use_cascade) {
            prefill_cascade_chunk_sizes(T, n_mb, mb_T);
            for (int i = 1; i < n_mb; ++i) mb_base[i] = mb_base[i - 1] + mb_T[i - 1];
        } else {
            mb_T[0] = use_asap ? T / 2 : T;
            mb_T[1] = use_asap ? T - T / 2 : 0;
            mb_base[1] = mb_T[0];
        }
        // Fixed offsets keep the exchange generations disjoint even if the
        // final chunk has a different size.  Cascade uses compact equal
        // strides; the legacy two-generation layout is retained bit-for-bit
        // when CASCADE_EP is disabled.
        const int cascade_tstride = use_cascade ? prefill_cascade_token_stride(max_T, n_mb) : 0;
        const size_t cascade_pstride = size_t(cascade_tstride) * k_used;
        auto pair_base_at = [&](int mb) -> size_t {
            return use_cascade ? size_t(mb) * cascade_pstride
                               : (mb ? max_pairs : 0);
        };
        auto pair_cap_at = [&](int mb) -> size_t {
            return use_cascade ? cascade_pstride
                               : (mb ? cap_pairs : max_pairs);
        };
        auto router_base_at = [&](int mb) -> size_t {
            return use_cascade ? size_t(mb) * cascade_pstride
                               : size_t(mb) * max_pairs;
        };
        auto exchange_row_at = [&](int mb) -> size_t {
            return use_cascade ? size_t(mb) * cascade_tstride
                               : size_t(mb ? max_T / 2 : 0);
        };

        const Exl3MoeMeta lay_meta{int(max_pairs), max_T,
                                   int(max_pairs) / 16 + n_exp,
                                   n_exp + int(max_pairs) / 64 + 8};
        const size_t meta_stride = size_t(lay_meta.total());

        // Pending deferred cold-wait + scatter: set at the end of each mb's
        // MoE dispatch, flushed at the next mb's pre-hot point (its pinned
        // generation and exl3_perm_out are still intact there), before PLE
        // (PLE reads all b_R rows), and at chunk end.
        struct PfPending {
            int mb = 0, mgen = 0, layer = -1, off = 0, T = 0;
            size_t pair_base = 0;
            bool active = false, has_cold = false, cold_two = false, p2p = false;
            bool staged = false;
            ColdExchange exchange = ColdExchange::Legacy;
        } pending{};
        auto finish_pending = [&]() {
            if (!pending.active) return;
            pf_mark(pf_ev_cw_start);
            const int g = pending.mb;
            const size_t pb = pending.pair_base;
            const int32_t* d_meta_p = S.moe_meta + pending.mgen * meta_stride;
            const int32_t* p_hdr  = d_meta_p + lay_meta.o_hdr();
            const int32_t* p_off  = d_meta_p + lay_meta.o_off();
            const int32_t* p_list = d_meta_p + lay_meta.o_list();
            const float*   p_w    = reinterpret_cast<const float*>(
                                        d_meta_p + lay_meta.o_w());
            if (pending.staged) {
                hipStreamWaitEvent(ps, pf_ev_copy_done_[g], 0);
            } else if (pending.has_cold) {
                hipStreamWaitEvent(ps, pf_ev_cold_[g], 0);
                if (pending.cold_two && pending.exchange != ColdExchange::LocalSum)
                    hipStreamWaitEvent(ps, pf_ev_cold2_[g], 0);
            }
            pf_mark(pf_ev_cw);
            float* f_sh_out = b_sh_out + size_t(pending.off) * H;
            const float* hot_out = S.exl3_perm_out + (use_cascade ? pb * H : 0);
            const float* cold_out = pending.p2p ? S.exl3_perm_out + pb * H
                                               : to_d0(sh_perm_out + pb * H);
            if (pending.exchange == ColdExchange::LocalSum)
                cold_out = pending.has_cold ? to_d0(sh_moe_out + exchange_row_at(g) * H)
                                            : nullptr;
            if (pending.staged)
                cold_out = hot_out;
            launch_exl3_moe_scatter(cold_out, hot_out, p_hdr, p_off, p_list,
                                    p_w, pending.T, H, b_hot_out, ps,
                                    pending.exchange == ColdExchange::LocalSum,
                                    ordered_combine);
            kernels::launch_add_fp32_to_fp32(f_sh_out, b_hot_out,
                                             size_t(pending.T) * H, ps);
            kernels::launch_gr_write_batch(b_R + size_t(pending.off) * hc_dim,
                                           f_sh_out,
                                           b_inj + size_t(pending.off) * hc,
                                           pending.T, H, hc, ps);
            // Scatter-done stamp: dev1's next same-generation cold dispatch
            // waits on this before rewriting the pinned out region.
            if (pf_ev_scat_[g]) hipEventRecord(pf_ev_scat_[g], ps);
            pf_mark(pf_ev_scat_done);
            if (b_dflash_cap) {
                const int dslot = dflash2_.tap_slot_for_layer(pending.layer);
                if (dslot >= 0) {
                    const int rskip = DFlash2Drafter::window_tail_skip(pending.T, pos0 + pending.off,
                                                                     dflash_win_floor);
                    if (rskip < pending.T) {
                        kernels::launch_dflash2_stream_mean(
                            b_R + size_t(pending.off + rskip) * hc_dim,
                            b_dflash_cap + size_t(pending.off + rskip) * size_t(spec_tap_width(H)),
                            pending.T - rskip, H, dslot, spec_tap_count(), ps);
                    }
                }
            }
            pending.active = false;
        };

        for (int l = 0; l < n_layers; ++l) {
            const auto& lw = layers_[l];
            const bool prune_l = ll_prune && (l == n_layers - 1);

            if (lw.has_ple) {
                finish_pending(); // PLE consumes every b_R row — flush first
                kernels::launch_gemm(lw.ple_key.type,   lw.ple_key.ptr,   b_ple_emb, b_ple_key, T, hc_dim, H, ps);
                kernels::launch_gemm(lw.ple_value.type, lw.ple_value.ptr, b_ple_emb, b_ple_val, T, H,      H, ps);
                kernels::launch_ple_postops_batch(
                    b_R, b_ple_key, b_ple_qry, b_ple_val, b_ple_g, b_ple_gated, b_ple_norm, ple_hist_dev_,
                    static_cast<const float*>(lw.ple_norm_key.ptr),
                    static_cast<const float*>(lw.ple_norm_query.ptr),
                    static_cast<const float*>(lw.ple_norm_conv.ptr),
                    static_cast<const float*>(lw.ple_conv1d.ptr),
                    T, H, hc, eps, ps);
            }

            for (int mb = 0; mb < n_mb; ++mb) {
            const int m0 = mb_base[mb], mT = mb_T[mb], m_pos0 = pos0 + m0;
            if (mT == 0) continue;
            float* m_R   = b_R   + size_t(m0) * hc_dim;
            float* m_inj = b_inj + size_t(m0) * hc;

            // Half 1: HC read -> GDN or QSA -> HC write (micro-batch rows)
            kernels::launch_rms_norm_grouped(m_R, static_cast<const float*>(lw.hc_attn_norm.ptr), b_xn, H, mT * hc, hc, eps, ps);
            kernels::launch_gemm(lw.hc_attn_down.type,   lw.hc_attn_down.ptr,   b_xn, b_lo,      mT, hc_lr,  hc_dim, ps);
            kernels::launch_gr_down_silu_batch(b_lo, mT, hc_lr, hc, ps);
            kernels::launch_gemm(lw.hc_attn_up.type,     lw.hc_attn_up.ptr,     b_lo, b_gate_hc, mT, hc_dim, hc_lr,  ps);
            kernels::launch_gr_pre_gated_batch(b_xn, b_gate_hc, b_mixed, mT, H, hc, ps);
            kernels::launch_gemm(lw.hc_attn_inject.type, lw.hc_attn_inject.ptr, b_xn, m_inj,     mT, hc,     hc_dim, ps);
            kernels::launch_f32_to_fp16_batch(b_mixed, e_x, mT * H, ps);

            if (lw.is_qsa) {
                const int n_head = static_cast<int>(cfg.head_count);
                const int n_kv   = static_cast<int>(cfg.head_count_kv);
                const int hd     = static_cast<int>(cfg.key_length);
                if (!exl3_mm(lw.attn_k, e_x, b_kraw, mT) || !exl3_mm(lw.attn_v, e_x, b_vraw, mT)) return false;
                if (kv_int8_) {
                    kernels::launch_qsa_k_norm_rope_append_batch_q8(b_kraw, b_vraw, static_cast<const float*>(lw.attn_k_norm.ptr),
                                                                    k_cache_q8_[l], k_scale_q8_[l], v_cache_q8_[l], v_scale_q8_[l],
                                                                    mT, n_kv, hd, static_cast<int>(cfg.rope_dim),
                                                                    m_pos0, max_seq_, cfg.rope_freq_base, eps, ps);
                } else {
                    kernels::launch_qsa_k_norm_rope_append_batch(b_kraw, b_vraw, static_cast<const float*>(lw.attn_k_norm.ptr),
                                                                 k_cache_[l], v_cache_[l], mT, n_kv, hd, static_cast<int>(cfg.rope_dim),
                                                                 m_pos0, max_seq_, cfg.rope_freq_base, eps, ps);
                }
                if (!exl3_mm(lw.attn_q, e_x, b_qfull, mT)) return false;
                kernels::launch_qsa_q_norm_rope_batch(b_qfull, static_cast<const float*>(lw.attn_q_norm.ptr), b_qfp16,
                                                      mT, n_head, hd, static_cast<int>(cfg.rope_dim), m_pos0, cfg.rope_freq_base, eps, ps);
                static const bool sparse_enabled = []() {
                    const char* e = std::getenv("UKA_QSA_SPARSE");
                    return !(e && e[0] == '0');
                }();
                const bool use_idx = sparse_enabled && lw.has_indexer && idx_k_cache_[l] != nullptr;
                const int idx_hd = static_cast<int>(cfg.indexer_key_length);
                const int idx_nh = static_cast<int>(cfg.indexer_head_count);
                if (use_idx) {
                    // EXL3 index_qk_proj emits [q(idx_nh*hd) | k(hd)] per token; split the slices.
                    if (!exl3_mm(lw.idx_q_proj, e_x, e_idx, mT)) return false;
                    hipMemcpy2DAsync(S.idx_k_raw, size_t(idx_hd) * 4, e_idx + idx_nh * idx_hd,
                                     size_t(idx_nh + 1) * idx_hd * 4, size_t(idx_hd) * 4, mT, hipMemcpyDeviceToDevice, ps);
                    kernels::launch_qsa_idx_k_norm_rope_pool_batch(
                        S.idx_k_raw, static_cast<const float*>(lw.idx_k_norm.ptr), idx_k_cache_[l],
                        mT, idx_hd, static_cast<int>(cfg.rope_dim), m_pos0, cfg.rope_freq_base, eps, ps);
                }
                const int idx_budget = static_cast<int>(cfg.indexer_top_k);
                if (kv_int8_ && use_idx && m_pos0 + mT > idx_budget) {
                    hipMemcpy2DAsync(S.idx_q_raw, size_t(idx_nh) * idx_hd * 4, e_idx,
                                     size_t(idx_nh + 1) * idx_hd * 4, size_t(idx_nh) * idx_hd * 4, mT, hipMemcpyDeviceToDevice, ps);
                    kernels::launch_qsa_idx_q_norm_rope_batch(
                        S.idx_q_raw, static_cast<const float*>(lw.idx_q_norm.ptr), S.idx_q_fp16,
                        mT, idx_nh, idx_hd, static_cast<int>(cfg.rope_dim), m_pos0, cfg.rope_freq_base, eps, ps);
                    kernels::launch_qsa_idx_select_tiles(
                        S.idx_q_fp16, idx_k_cache_[l], S.idx_tile_ids, S.idx_tile_cnt,
                        mT, m_pos0, idx_budget / 32, 8, 32, kernels::kMaxSparseTiles, ps);
                    if (dfly2_exporter_) {
                        const int slot = dfly2_pair_slot(l);
                        if (slot >= 0 &&
                            !dfly2_stage_prefill_tiles(slot, m0, S.idx_tile_ids, S.idx_tile_cnt,
                                                       (mT + 15) / 16, ps, err)) {
                            return false;
                        }
                    }
                    kernels::launch_qsa_prefill_attn_gated_q8_sparse(
                        b_qfp16, b_qfull,
                        k_cache_q8_[l], k_scale_q8_[l], v_cache_q8_[l], v_scale_q8_[l],
                        S.idx_tile_ids, S.idx_tile_cnt, kernels::kMaxSparseTiles,
                        b_attn, mT, n_head, n_kv, hd, m_pos0, max_seq_, 1.0f / std::sqrt(float(hd)), ps);
                } else if (kv_int8_) {
                    kernels::launch_qsa_prefill_attn_gated_q8(b_qfp16, b_qfull,
                                                              k_cache_q8_[l], k_scale_q8_[l], v_cache_q8_[l], v_scale_q8_[l],
                                                              b_attn, mT, n_head, n_kv, hd, m_pos0, max_seq_, 1.0f / std::sqrt(float(hd)), ps);
                } else {
                    kernels::launch_qsa_prefill_attn_gated(b_qfp16, b_qfull, k_cache_[l], v_cache_[l], b_attn,
                                                           mT, n_head, n_kv, hd, m_pos0, max_seq_, 1.0f / std::sqrt(float(hd)), ps);
                }
                kernels::launch_f32_to_fp16_batch(b_attn, e_x, mT * n_head * hd, ps);
                if (!exl3_mm(lw.attn_output, e_x, b_bout, mT)) return false;
            } else {
                if (!exl3_mm(lw.attn_qkv, e_x, b_qkv, mT)) return false;
                kernels::launch_gdn_chunk_conv_silu_l2(gdn_conv_base(l), gdn_conv_base(l), b_qkv, static_cast<const float*>(lw.ssm_conv1d.ptr),
                                                       b_h, mT, gdn_width_, h_k, Sd, eps, ps);
                kernels::launch_gemm(lw.ssm_alpha.type, lw.ssm_alpha.ptr, b_mixed, b_alpha, mT, h_v, H, ps);
                kernels::launch_gemm(lw.ssm_beta.type,  lw.ssm_beta.ptr,  b_mixed, b_beta,  mT, h_v, H, ps);
                kernels::launch_gdn_chunk_alpha_beta_gate(b_alpha, static_cast<const float*>(lw.ssm_dt_bias.ptr),
                                                          static_cast<const float*>(lw.ssm_a.ptr), b_beta, b_ggate, mT, h_v, ps);
                if (!exl3_mm(lw.attn_gate, e_x, b_z, mT)) return false;
                // The checkpoint stores q/k as h_k grouped heads; expand to the h_v
                // value-head layout the chunked GDN kernel consumes, then append v.
                launch_exl3_expand_qk_batch(b_h, e_qkexp, h_k, h_v, Sd, mT, gdn_width_, Cexp, ps);
                hipMemcpy2DAsync(e_qkexp + 2 * V, size_t(Cexp) * 4, b_h + 2 * qk, size_t(gdn_width_) * 4,
                                 size_t(V) * 4, mT, hipMemcpyDeviceToDevice, ps);
                kernels::launch_gdn_chunk_step_out_norm(gdn_state_base(l), gdn_state_base(l), e_qkexp, b_ggate, b_beta, b_z,
                                                        static_cast<const float*>(lw.ssm_norm.ptr), b_y,
                                                        mT, Cexp, h_v, h_v, Sd, eps, ps);
                kernels::launch_f32_to_fp16_batch(b_y, e_x, mT * V, ps);
                if (!exl3_mm(lw.ssm_out, e_x, b_bout, mT)) return false;
            }
            kernels::launch_gr_write_batch(m_R, b_bout, m_inj, mT, H, hc, ps);
            pf_mark(pf_ev_h1);

            // Last-layer MoE pruning: only the final chunk's last row feeds lm_head,
            // so Half 2 runs on that row alone (fT == 1). For earlier chunks the
            // last layer's MoE output is never consumed; skip it entirely (fT == 0).
            const int  fT    = !prune_l ? mT : (last_chunk && mb == n_mb - 1) ? 1 : 0;
            const int  f_off = prune_l ? (m0 + mT - 1) : m0;
            if (fT == 0) { pf_mark(pf_ev_rt); pf_mark(pf_ev_sh); pf_mark(pf_ev_gat);
                          pf_mark(pf_ev_cs); pf_mark(pf_ev_cgu); pf_mark(pf_ev_csw);
                          pf_mark(pf_ev_ce); pf_mark(pf_ev_gu);
                          pf_mark(pf_ev_sw); pf_mark(pf_ev_hot);
                          finish_pending();
                          pf_mark(pf_ev_moe); continue; }
            float* f_R      = b_R      + size_t(f_off) * hc_dim;
            float* f_sh_out = b_sh_out + size_t(f_off) * H;
            float* f_inj    = b_inj    + size_t(f_off) * hc;
            __half* f_xfp16 = b_xfp16  + size_t(f_off) * H;

            // Half 2: HC read -> Router -> grouped dual-GPU MoE -> HC write
            kernels::launch_rms_norm_grouped(f_R, static_cast<const float*>(lw.hc_ffn_norm.ptr), b_xn, H, fT * hc, hc, eps, ps);
            kernels::launch_gemm(lw.hc_ffn_down.type,   lw.hc_ffn_down.ptr,   b_xn, b_lo,      fT, hc_lr,  hc_dim, ps);
            kernels::launch_gr_down_silu_batch(b_lo, fT, hc_lr, hc, ps);
            kernels::launch_gemm(lw.hc_ffn_up.type,     lw.hc_ffn_up.ptr,     b_lo, b_gate_hc, fT, hc_dim, hc_lr,  ps);
            kernels::launch_gr_pre_gated_batch(b_xn, b_gate_hc, b_mixed, fT, H, hc, ps);

            kernels::launch_gemm(lw.ffn_gate_inp.type, lw.ffn_gate_inp.ptr, b_mixed, b_rlogits, fT, n_exp, H, ps);
            const size_t router_base = router_base_at(mb);
            kernels::launch_router_top10_batch(b_rlogits, to_d0(sh_rids + router_base),
                                               to_d0(sh_rw + router_base), fT, n_exp, k_used, ps);
            if (pf_p2p_ok_) {
                // dev1's P2P gather reads this mb's b_xfp16 rows lazily; wait
                // for last layer's cold dispatch before overwriting them.
                hipStreamWaitEvent(ps, pf_ev_cold_[mb], 0);
                hipStreamWaitEvent(ps, pf_ev_cold2_[mb], 0);
            }
            kernels::launch_f32_to_fp16_batch(b_mixed, f_xfp16, fT * H, ps);
            if (gpu_moe_enabled) {
                // Router ids/weights land in pinned memory; this event lets the
                // host bucket pairs while inject + shared expert still run on GPU.
                hipEventRecord(pf_ev_router_[mb], ps);
                pf_mark(pf_ev_rt);
            } else {
                hipMemcpyAsync(sh_x_fp16, f_xfp16, size_t(fT) * H * sizeof(__half), hipMemcpyDeviceToHost, ps);
            }

            // Inject + Shared Expert (EXL3) run while the host gathers expert rows below
            kernels::launch_gemm(lw.hc_ffn_inject.type, lw.hc_ffn_inject.ptr, b_xn, f_inj, fT, hc, hc_dim, ps);
            if (!exl3_mm(lw.ffn_gate_shexp, f_xfp16, b_sh_g, fT, true) || !exl3_mm(lw.ffn_up_shexp, f_xfp16, b_sh_u, fT, true)) return false;
            kernels::launch_swiglu(b_sh_g, b_sh_u, b_sh_g, fT * FFN, ps);
            kernels::launch_f32_to_fp16_batch(b_sh_g, e_x, fT * FFN, ps);
            if (!exl3_mm(lw.ffn_down_shexp, e_x, f_sh_out, fT, true)) return false;
            kernels::launch_shared_gate_scale_batch(b_mixed, static_cast<const float*>(lw.ffn_gate_inp_shexp.ptr), f_sh_out, fT, H, ps);
            pf_mark(pf_ev_sh);
            if (prof) pf_t_bucket = now_ms();
            // Device-side routing-table build: when every cold expert is
            // grouped-dispatchable (no path3 slices) and no debug feature
            // needs host-side routing data, the pair slots / task lists /
            // counts / split are produced on-stream — no router sync, no
            // bucketing, no meta H2D on the host.
            bool moe_psl_free = true;
            for (const auto& e : lw.exl3_experts) {
                const bool mul1 = e.gate.cb == Exl3Codebook::MUL1 &&
                                  e.up.cb == Exl3Codebook::MUL1 &&
                                  e.down.cb == Exl3Codebook::MUL1;
                const bool r45 = (e.gate.bits_x2() == 4 || e.gate.bits_x2() == 5) &&
                                 (e.up.bits_x2() == 4 || e.up.bits_x2() == 5) &&
                                 (e.down.bits_x2() == 4 || e.down.bits_x2() == 5);
                if (!(mul1 && r45)) { moe_psl_free = false; break; }
            }
            const bool gpu_meta = gpu_moe_enabled && moe_psl_free &&
                rt_.has_helper() &&
                (rt_.helper().arch.rfind("gfx1151", 0) == 0 ||
                 rt_.helper().arch.rfind("gfx1201", 0) == 0) &&
                rt_.primary().arch.rfind("gfx1201", 0) == 0 &&
                !expert_trace_fp_ && !getenv("UKA_NO_GPU_META") &&
                !getenv("UKA_COLD_PRUNE");
            if (gpu_moe_enabled && !gpu_meta) hipEventSynchronize(pf_ev_router_[mb]);
            else if (!gpu_moe_enabled)        hipStreamSynchronize(ps);
            if (prof) { pf_rt_ts.push_back(now_ms()); pf_host_wait += pf_rt_ts.back() - pf_t_bucket; pf_t_bucket = pf_rt_ts.back(); }

            const int32_t* mb_rids = sh_rids + router_base;
            const float*   mb_rw   = sh_rw   + router_base;
            int pc = 0, ph = 0, P = 0, cold_p0_2 = 0;
            hot_slices.clear();
            cold_slices.clear();
            if (!gpu_moe_enabled || !gpu_meta) {
            // Group routed (token, weight) pairs by expert: cold (8060S UMA) slices
            // first, hot (R9700 VRAM) slices after — each expert gets one batched GEMM.
            for (auto& b : buckets) b.clear();
            for (int t = 0; t < fT; ++t) tok_pairs[t].clear();
            pair_src.clear();
            pair_w.clear();
            for (int t = 0; t < fT; ++t) {
                for (int j = 0; j < k_used; ++j) {
                    const int eid = mb_rids[t * k_used + j];
                    const float w = mb_rw[t * k_used + j];
                    if (eid >= 0 && eid < n_exp) {
                        ++expert_counts_[size_t(l) * n_exp + eid];
                        buckets[eid].push_back({t, w});
                    }
                }
            }
            for (int eid = 0; eid < n_exp; ++eid) {
                if (buckets[eid].empty()) continue;
                if (lw.hot_slot[eid] >= 0) ph += static_cast<int>(buckets[eid].size());
                else                       pc += static_cast<int>(buckets[eid].size());
            }
            P = pc + ph;
            // Slots are ordered cold-slices-first ([0,pc) cold, [pc,P) hot), but
            // experts are visited in eid order — pair metadata must be indexed by
            // the assigned slot, not append order, or gather/scatter cross pairs.
            pair_src.resize(P);
            pair_w.resize(P);
            int c_off = 0, h_off = pc;
            for (int eid = 0; eid < n_exp; ++eid) {
                auto& b = buckets[eid];
                if (b.empty()) continue;
                const bool hot = lw.hot_slot[eid] >= 0;
                const int p0 = hot ? h_off : c_off;
                if (hot) { h_off += static_cast<int>(b.size()); hot_slices.push_back({eid, p0, static_cast<int>(b.size())}); }
                else     { c_off += static_cast<int>(b.size()); cold_slices.push_back({eid, p0, static_cast<int>(b.size())}); }
                int p = p0;
                for (auto [tok, w] : b) {
                    pair_src[p] = tok;
                    pair_w[p] = w;
                    tok_pairs[tok].push_back(p++);
                }
            }
            if (prof) { pf_host_bucket += now_ms() - pf_t_bucket; pf_t_meta = now_ms(); }
            if (expert_trace_fp_) {
                std::fprintf(expert_trace_fp_, "prefill,%d,%d,%d,%d,%d,%d,%d,", m_pos0, fT, l, ph, pc,
                             static_cast<int>(hot_slices.size()), static_cast<int>(cold_slices.size()));
                bool first = true;
                for (int eid = 0; eid < n_exp; ++eid) {
                    if (buckets[eid].empty()) continue;
                    std::fprintf(expert_trace_fp_, "%s%d", (first ? "" : ";"), eid);
                    first = false;
                }
                std::fputc('\n', expert_trace_fp_);
            }
            } // !gpu_moe_enabled || !gpu_meta
            if (gpu_moe_enabled) {
                // Peer access (enabled once at init) lets the 8060S gather
                // cold rows straight out of dev0 b_xfp16 and write cold
                // outputs straight into dev0 exl3_perm_out (cold slots [0,pc)
                // are unused by hot experts), so the scatter reads VRAM
                // instead of pinned over OCuLink.
                const bool p2p_ok = pf_p2p_ok_ && !gpu_meta;
                const Exl3MoeMeta& lay = lay_meta;
                // Pack pair metadata: [src MP | w MP | list MP | off MT+1 |
                //   grp MP | path MP | ata 3capA | bta 3capB | cpa MP |
                //   fta 4capB | cbta 3capB | ccpa MP | cta 3capA | cfta 4capB |
                //   hdr 32] at static Exl3MoeMeta offsets (same layout in dev0
                //   VRAM and pinned, each device reads only its own sections).
                // Under ASAP each micro-batch owns two generations alternating
                // by layer parity: this mb's deferred scatter still reads gen
                // mb*2+(l&1) while the same mb builds layer l+1's tables into
                // the other parity slot. Without ASAP meta keeps two parity
                // generations (none for the device build — it is stream-
                // ordered through ps).
                const int mgen = use_asap ? mb * 2 + (l & 1)
                                        : (gpu_meta ? 0 : (l & 1));
                if (!gpu_meta && pf_ev_meta_[0][0]) {
                    // dev1 grouped kernels dereference the pinned task lists at
                    // kernel-run time, not launch time. Without a fence, the
                    // host would rewrite them while last layers' cold work is
                    // still queued. Alternate two generations and only
                    // overwrite one after the cold dispatch from two layers
                    // ago has drained. (The device build is stream-ordered
                    // through ps and needs no parity fence.)
                    hipEventSynchronize(pf_ev_meta_[mgen][0]);
                    hipEventSynchronize(pf_ev_meta_[mgen][1]);
                }
                int32_t* sh_meta_g = sh_meta + mgen * meta_stride;
                Exl3Expert* sh_exp_g = sh_exp + size_t(mgen) * n_exp;
                int32_t* d_meta_g  = S.moe_meta + mgen * meta_stride;
                int32_t* m_src  = sh_meta_g + lay.o_src();
                float*   m_w    = reinterpret_cast<float*>(sh_meta_g + lay.o_w());
                int32_t* m_list = sh_meta_g + lay.o_list();
                int32_t* m_off  = sh_meta_g + lay.o_off();
                int32_t* m_grp  = sh_meta_g + lay.o_grp();
                int32_t* m_path = sh_meta_g + lay.o_path();
                int32_t* m_ata  = sh_meta_g + lay.o_ata();
                int32_t* m_cbta = sh_meta_g + lay.o_cbta();
                int32_t* m_ccpa = sh_meta_g + lay.o_ccpa();
                int32_t* m_cta  = sh_meta_g + lay.o_cta();
                int32_t* m_cfta = sh_meta_g + lay.o_cfta();
                int32_t* m_hdr  = sh_meta_g + lay.o_hdr();
                if (gpu_meta) {
                    // Stream-ordered table build on dev0 — writes dev0 meta
                    // and the pinned cold sections dev1 reads.
                    hipMemcpyAsync(S.dev_hot, lw.hot_slot.data(),
                                   size_t(n_exp) * sizeof(int32_t),
                                   hipMemcpyHostToDevice, ps);
                    hipMemcpyAsync(S.dev_exp, lw.exl3_experts.data(),
                                   size_t(n_exp) * sizeof(Exl3Expert),
                                   hipMemcpyHostToDevice, ps);
                    // dev1 lazily reads the pinned sections of this generation;
                    // the device build must wait for the cold dispatch that
                    // consumed this same generation two layers ago.
                    hipStreamWaitEvent(ps, pf_ev_meta_[mgen][0], 0);
                    hipStreamWaitEvent(ps, pf_ev_meta_[mgen][1], 0);
                    if (launch_exl3_moe_meta_build(
                            to_d0(mb_rids), to_d0(mb_rw), fT, k_used, n_exp,
                            S.dev_hot, S.dev_exp, d_meta_g,
                            to_d0(sh_meta_g), S.moe_exp, to_d0(sh_exp_g),
                            S.moe_scratch, lay, ps) != hipSuccess) {
                        err = "EXL3 MoE meta build launch failed";
                        return false;
                    }
                    // Host does not learn pc/ph/P: consumers read the hdr.
                }
                if (!gpu_meta) {
                int acc = 0;
                for (int t = 0; t < fT; ++t) {
                    m_off[t] = acc;
                    for (int32_t p : tok_pairs[t]) m_list[acc++] = p;
                }
                m_off[fT] = acc;
                std::memcpy(m_src, pair_src.data(), size_t(P) * sizeof(int32_t));
                std::memcpy(m_w, pair_w.data(), size_t(P) * sizeof(float));
                // Compact hot experts into a device table; emit one task list
                // per kernel path so each stage takes a handful of launches.
                int nG = 0, nA = 0, nB = 0, nC = 0, nF = 0;
                for (const Slice& sl : hot_slices) {
                    const int g = nG++;
                    sh_exp_g[g] = lw.exl3_experts[sl.eid];
                    // Always fp8-tiled: mpath must not depend on sl.m — the
                    // ASAP split changes slice sizes, and the paths quantize
                    // x differently (fp8 pack vs fp16 vs fp32 fused), so any
                    // size-based choice breaks bitwise parity with unsplit.
                    const int mpath = 0;
                    for (int p = sl.p0; p < sl.p0 + sl.m; ++p) { m_grp[p] = g; m_path[p] = mpath; }
                    for (int r = 0; r < sl.m; r += 64) {
                        m_ata[nA * 3] = g; m_ata[nA * 3 + 1] = sl.p0 + r;
                        m_ata[nA * 3 + 2] = std::min(64, sl.m - r); ++nA;
                    }
                }
                // Cold task lists (read by 8060S grouped kernels through pinned
                // VA). gfx1151 launch() maps m<8->fused, m>=8->gemm in 16-row
                // tiles, except m==16/64 -> fp16 tiled_gemm (cta 16-row tiles,
                // m==64 splits as tiled_gemm<4> == 4 identical Group=1 tiles).
                // The grouped fused/tiled kernels only cover MUL1 + bits 4/5;
                // anything else stays per-slice (path 3 = untouched by the
                // grouped kernels). Cold experts share sh_exp after the hot.
                int nBc = 0, nCc = 0, nCt = 0, nFc = 0;
                // Split point for running the cold slices as two chunks on two
                // helper streams (their gu->sw->down chains overlap). Balance by
                // rough decode cost, not pairs: a gemm/tiled task decodes the
                // full weight matrix via weight() while a fused slice shares
                // one decode over its <=8 rows — approx 2:1.
                cold_psl.clear();
                // First pass: total weighted cost to find the midpoint.
                int ccost = 0;
                for (const Slice& sl : cold_slices)
                    ccost += sl.m >= 8 ? 2 : 1;
                int cacc = 0;
                for (const Slice& sl : cold_slices) {
                    const int wgt = sl.m >= 8 ? 2 : 1;
                    if (!cold_p0_2 && ccost > 0 && cacc >= ccost / 2 && cacc > 0)
                        cold_p0_2 = sl.p0;
                    cacc += wgt;
                    const Exl3Expert& e = lw.exl3_experts[sl.eid];
                    const bool mul1 = e.gate.cb == Exl3Codebook::MUL1 &&
                                      e.up.cb == Exl3Codebook::MUL1 &&
                                      e.down.cb == Exl3Codebook::MUL1;
                    const bool r45 = (e.gate.bits_x2() == 4 || e.gate.bits_x2() == 5) &&
                                     (e.up.bits_x2() == 4 || e.up.bits_x2() == 5) &&
                                     (e.down.bits_x2() == 4 || e.down.bits_x2() == 5);
                    // Split-invariant classification (same reason as hot):
                    // every grouped cold slice runs the 64-row gemm tasks;
                    // the fused/tiled size classes would pick different
                    // kernels after the ASAP split halves slice sizes.
                    const int mpath = (mul1 && r45) ? 1 : 3;
                    if (mpath == 3) {
                        cold_psl.push_back(sl);
                        for (int p = sl.p0; p < sl.p0 + sl.m; ++p) { m_grp[p] = -1; m_path[p] = 3; }
                    } else {
                        const int g = nG++;
                        sh_exp_g[g] = e;
                        for (int p = sl.p0; p < sl.p0 + sl.m; ++p) { m_grp[p] = g; m_path[p] = mpath; }
                        // <=64-row tasks share one decoded weight tile
                        // across up to 4 stacked wmma row tiles.
                        for (int r = 0; r < sl.m; r += 64) {
                            m_cbta[nBc * 3] = g; m_cbta[nBc * 3 + 1] = sl.p0 + r;
                            m_cbta[nBc * 3 + 2] = std::min(64, sl.m - r); ++nBc;
                        }
                    }
                }
                if (prof) { pf_host_meta += now_ms() - pf_t_meta; pf_nA += nA; pf_nB += nB; pf_nC += nC; pf_nBc += nBc; pf_nCc += nCc; pf_nCt += nCt; pf_nF += nF; pf_nFc += nFc; }
                // hdr mirrors what the device build emits — the grouped
                // kernels read all counts/split from it.
                m_hdr[kMoePc] = pc; m_hdr[kMoePh] = ph;
                m_hdr[kMoeNa] = nA; m_hdr[kMoeNb] = nB;
                m_hdr[kMoeNc] = nC; m_hdr[kMoeNf] = nF;
                m_hdr[kMoeNbc] = nBc; m_hdr[kMoeNcc] = nCc;
                m_hdr[kMoeNct] = nCt; m_hdr[kMoeNfc] = nFc;
                m_hdr[kMoeSp] = cold_p0_2; m_hdr[kMoeP] = P;
                m_hdr[kMoeNg] = nG;
                hipMemcpyAsync(d_meta_g, sh_meta_g,
                               size_t(lay.o_cbta()) * sizeof(int32_t),
                               hipMemcpyHostToDevice, ps);
                hipMemcpyAsync(d_meta_g + lay.o_hdr(), m_hdr,
                               32 * sizeof(int32_t), hipMemcpyHostToDevice, ps);
                if (nG > 0)
                    hipMemcpyAsync(S.moe_exp, sh_exp_g, size_t(nG) * sizeof(Exl3Expert),
                                   hipMemcpyHostToDevice, ps);
                } // !gpu_meta
                const int32_t* d_src  = d_meta_g + lay.o_src();
                const int32_t* d_grp  = d_meta_g + lay.o_grp();
                const int32_t* d_path = d_meta_g + lay.o_path();
                const int32_t* d_ata  = d_meta_g + lay.o_ata();
                const int32_t* d_bta  = d_meta_g + lay.o_bta();
                const int32_t* d_cpa  = d_meta_g + lay.o_cpa();
                const int32_t* d_fta  = d_meta_g + lay.o_fta();
                const int32_t* d_hdr  = d_meta_g + lay.o_hdr();
                const int32_t* m_hdr_p = sh_meta_g + lay.o_hdr();
                // GPU gather: hot slots -> VRAM. With peer access the 8060S
                // gathers its own cold rows from b_xfp16; without it this one
                // kernel covers cold -> pinned as well.
                const ColdExchange exchange = !p2p_ok && rt_.has_helper()
                    ? cold_exchange : ColdExchange::Legacy;
                const bool cold_local = exchange != ColdExchange::Legacy;
                const int g0 = p2p_ok ? pc : 0;
                const size_t pb = pair_base_at(mb); // this mb's pinned generation base
                if (!p2p_ok) {
                    // dev1 may still be reading this generation's gathered
                    // rows for the previous layer's cold dispatch.
                    hipStreamWaitEvent(ps, pf_ev_cold_[mb], 0);
                    hipStreamWaitEvent(ps, pf_ev_cold2_[mb], 0);
                }
                const int pair_capacity = int(pair_cap_at(mb));
                __half* exchange_x = sh_x_fp16 + exchange_row_at(mb) * H;
                if (cold_local && (pc > 0 || gpu_meta)) {
                    if (!exl3_status(hipMemcpyAsync(exchange_x, f_xfp16,
                            size_t(fT) * H * sizeof(__half), hipMemcpyDeviceToHost, ps), err))
                        return false;
                    // The device builder keeps these tables in VRAM. Copy
                    // only the prefix consumed by helper gather and reduce.
                    if (gpu_meta && !exl3_status(hipMemcpyAsync(sh_meta_g, d_meta_g,
                            size_t(exchange == ColdExchange::LocalSum ? lay.o_off() + fT + 1 : lay.mp) *
                                sizeof(int32_t), hipMemcpyDeviceToHost, ps), err))
                        return false;
                    launch_exl3_moe_gather(reinterpret_cast<const _Float16*>(f_xfp16),
                                           d_src, nullptr,
                                           reinterpret_cast<_Float16*>(S.exl3_perm_x),
                                           d_hdr, 0, gpu_meta ? pair_capacity : P, H, ps,
                                           true);
                } else if (gpu_meta || P - g0 > 0)
                    launch_exl3_moe_gather(reinterpret_cast<const _Float16*>(f_xfp16), d_src,
                                           reinterpret_cast<_Float16*>(to_d0(sh_perm_x + pb * H)),
                                           reinterpret_cast<_Float16*>(S.exl3_perm_x), d_hdr, g0,
                                           gpu_meta ? pair_capacity : P - g0, H, ps);
                if (!p2p_ok) hipEventRecord(pf_ev_gather_[mb], ps);
                pf_mark(pf_ev_gat);

                // 8060S Cold Experts first (overlaps R9700 hot work); everything is UMA.
                const bool has_cold = pc > 0 || gpu_meta;
                bool cold_two = false;
                if (has_cold) {
                    if (!rt_.has_helper()) { err = "EXL3 cold experts require the 8060S helper"; return false; }
                    hipSetDevice(rt_.helper().id);
                    // Second helper stream: the two cold chunks' gu->sw->down
                    // chains overlap on the 8060S (same math per element, just
                    // disjoint slot ranges on disjoint buffer rows).
                    static hipStream_t hs2 = nullptr;
                    if (!hs2) hipStreamCreateWithFlags(&hs2, hipStreamNonBlocking);
                    const __half* cx = to_d1(sh_perm_x + pb * H);
                    float* cg = to_d1(sh_perm_g + pb * FFN);
                    float* cu = to_d1(sh_perm_u + pb * FFN);
                    __half* ch = to_d1(sh_perm_h + pb * FFN);
                    __half* cxr = to_d1(sh_xr_c + pb * H);
                    __half* cxr2 = to_d1(sh_xr_c2 + pb * H);
                    // With peer access, cold outputs land straight in dev0
                    // exl3_perm_out slots [0,pc) — the scatter then reads VRAM.
                    float* co = p2p_ok ? S.exl3_perm_out + pb * H : to_d1(sh_perm_out + pb * H);
                    if (!p2p_ok) {
                        hipStreamWaitEvent(hs, pf_ev_gather_[mb], 0);
                        hipStreamWaitEvent(hs2, pf_ev_gather_[mb], 0);
                    }
                    if (use_asap) {
                        // Keep this generation's pinned out intact until the
                        // pending scatter that consumed it has completed.
                        hipStreamWaitEvent(hs, pf_ev_scat_[mb], 0);
                        hipStreamWaitEvent(hs2, pf_ev_scat_[mb], 0);
                    }
                    // Grouped batched dispatch for cold slices: every grouped
                    // slice runs the 64-row cbta gemm tasks (mpath is format-
                    // only now — see the classification above). Pinned metadata
                    // is read through dev1 VAs.
                    static const bool grouped_cold =
                        rt_.helper().arch.rfind("gfx1151", 0) == 0 ||
                        rt_.helper().arch.rfind("gfx1201", 0) == 0;
                    const int32_t* cgrp  = to_d1(m_grp);
                    const int32_t* cpath = to_d1(m_path);
                    const int32_t* cbta  = to_d1(m_cbta);
                    // Both builders emit only cbta tasks for grouped cold
                    // experts. Skip the empty tiled and split-K dispatches
                    // while retaining the old launch sequence in legacy mode.
                    const int32_t* ccpa  = cold_local ? nullptr : to_d1(m_ccpa);
                    const int32_t* ccta  = cold_local ? nullptr : to_d1(m_cta);
                    const int32_t* cfta  = cold_local ? nullptr : to_d1(m_cfta);
                    const Exl3Expert* cexp = to_d1(sh_exp_g);
                    const int32_t* chdr  = to_d1(m_hdr_p);
                    if (grouped_cold) {
                        pf_mark(pf_ev_cs, hs);
                        cold_two = gpu_meta || cold_p0_2 > 0;
                        if (p2p_ok) {
                            // Each stream gathers its own chunk's rows over
                            // P2P (m_src is host-written pinned, b_xfp16 dev0).
                            const int gc1 = cold_two ? cold_p0_2 : pc;
                            hipStreamWaitEvent(hs, pf_ev_router_[mb], 0);
                            // The other helper stream may still be reading
                            // this generation's gathered rows from last layer.
                            hipStreamWaitEvent(hs, pf_ev_cold2_[mb], 0);
                            launch_exl3_moe_gather(
                                reinterpret_cast<const _Float16*>(f_xfp16),
                                to_d1(m_src),
                                reinterpret_cast<_Float16*>(to_d1(sh_perm_x + pb * H)),
                                nullptr, to_d1(m_hdr_p), 0, gc1, H, hs);
                            if (cold_two) {
                                hipStreamWaitEvent(hs2, pf_ev_router_[mb], 0);
                                hipStreamWaitEvent(hs2, pf_ev_cold_[mb], 0);
                                launch_exl3_moe_gather(
                                    reinterpret_cast<const _Float16*>(f_xfp16),
                                    to_d1(m_src),
                                    reinterpret_cast<_Float16*>(to_d1(sh_perm_x + pb * H)),
                                    nullptr, to_d1(m_hdr_p), gc1, pc - gc1, H, hs2);
                            }
                        }
                        // Both chunks are always dispatched: kernels read the
                        // split/counts from hdr and self-prune, so the host
                        // needs no routing data (mode 0 = [0, sp or pc),
                        // mode 1 = [sp, pc)).
                        // Grouped prep can read the token rows directly.
                        // Per-slice GEMMs still need contiguous gathered rows.
                        const int32_t* token_src = cold_local && (gpu_meta || cold_psl.empty())
                            ? to_d1(m_src) : nullptr;
                        const __half* gate_up_x = token_src ? to_d1(exchange_x) : cx;
                        auto cold_chunk = [&](int mode, __half* cxr_, int pid,
                                              hipStream_t s2, bool mark) -> hipError_t {
                            if (cold_local && !token_src)
                                launch_exl3_moe_cold_gather(
                                    reinterpret_cast<const _Float16*>(to_d1(exchange_x)),
                                    to_d1(m_src),
                                    reinterpret_cast<_Float16*>(to_d1(sh_perm_x + pb * H)),
                                    chdr, mode, pair_capacity, H, s2);
                            hipError_t st = launch_exl3_pf_moe_stage(
                                cexp, cgrp, cpath, chdr, mode, nullptr, cbta,
                                ccpa, ccta, cfta, int(max_pairs), n_exp, 0,
                                FFN, H,
                                reinterpret_cast<const _Float16*>(gate_up_x),
                                reinterpret_cast<_Float16*>(cxr_), cg, s2, pid, 64, token_src);
                            if (st == hipSuccess)
                                st = launch_exl3_pf_moe_stage(
                                    cexp, cgrp, cpath, chdr, mode, nullptr,
                                    cbta, ccpa, ccta, cfta, int(max_pairs),
                                    n_exp, 1, FFN, H,
                                    reinterpret_cast<const _Float16*>(gate_up_x),
                                    reinterpret_cast<_Float16*>(cxr_), cu, s2, pid, 64, token_src);
                            if (st != hipSuccess) return st;
                            if (!gpu_meta) {
                                const int p0c = mode == 0 ? 0 : cold_p0_2;
                                const int pcc = mode == 0
                                    ? (cold_p0_2 > 0 ? cold_p0_2 : pc)
                                    : (cold_p0_2 > 0 ? pc - cold_p0_2 : 0);
                                for (const Slice& sl : cold_psl) {
                                    if (sl.p0 < p0c || sl.p0 >= p0c + pcc) continue;
                                    const Exl3Expert& e = lw.exl3_experts[sl.eid];
                                    const __half* x = cx + size_t(sl.p0) * H;
                                    st = exl3_gemm(e.gate, x, cg + size_t(sl.p0) * FFN, cxr_, sl.m, s2);
                                    if (st == hipSuccess)
                                        st = exl3_gemm(e.up, x, cu + size_t(sl.p0) * FFN, cxr_, sl.m, s2);
                                    if (st != hipSuccess) return st;
                                }
                            }
                            if (mark) pf_mark(pf_ev_cgu, s2);
                            launch_exl3_moe_swiglu_rng(cg, cu, chdr, mode, FFN,
                                                       int(max_pairs), s2);
                            launch_exl3_moe_f32_to_fp16_rng(
                                cg, reinterpret_cast<_Float16*>(ch), chdr,
                                mode, FFN, int(max_pairs), s2);
                            if (mark) pf_mark(pf_ev_csw, s2);
                            st = launch_exl3_pf_moe_stage(
                                cexp, cgrp, cpath, chdr, mode, nullptr, cbta,
                                ccpa, ccta, cfta, int(max_pairs), n_exp, 2,
                                H, FFN,
                                reinterpret_cast<const _Float16*>(ch),
                                reinterpret_cast<_Float16*>(cxr_), co, s2, pid, 64);
                            if (st != hipSuccess) return st;
                            if (!gpu_meta) {
                                const int p0c = mode == 0 ? 0 : cold_p0_2;
                                const int pcc = mode == 0
                                    ? (cold_p0_2 > 0 ? cold_p0_2 : pc)
                                    : (cold_p0_2 > 0 ? pc - cold_p0_2 : 0);
                                for (const Slice& sl : cold_psl) {
                                    if (sl.p0 < p0c || sl.p0 >= p0c + pcc) continue;
                                    const Exl3Expert& e = lw.exl3_experts[sl.eid];
                                    st = exl3_gemm(e.down, ch + size_t(sl.p0) * FFN, co + size_t(sl.p0) * H, cxr_, sl.m, s2);
                                    if (st != hipSuccess) return st;
                                }
                            }
                            return hipSuccess;
                        };
                        hipError_t st = cold_chunk(0, cxr, 0, hs, true);
                        if (cold_two) {
                            const hipError_t st2 = cold_chunk(1, cxr2, 1, hs2, false);
                            if (st == hipSuccess) st = st2;
                        }
                        hipEventRecord(pf_ev_cold2_[mb], hs2);
                        if (!exl3_status(st, err)) { hipSetDevice(rt_.primary().id); return false; }
                    } else {
                        if (cold_local)
                            launch_exl3_moe_gather(
                                reinterpret_cast<const _Float16*>(to_d1(exchange_x)),
                                to_d1(m_src), reinterpret_cast<_Float16*>(to_d1(sh_perm_x + pb * H)),
                                nullptr, chdr, 0, pc, H, hs);
                        if (p2p_ok) {
                            hipStreamWaitEvent(hs, pf_ev_router_[mb], 0);
                            hipStreamWaitEvent(hs, pf_ev_cold2_[mb], 0);
                            launch_exl3_moe_gather(
                                reinterpret_cast<const _Float16*>(f_xfp16),
                                to_d1(m_src),
                                reinterpret_cast<_Float16*>(to_d1(sh_perm_x + pb * H)),
                                nullptr, to_d1(m_hdr_p), 0, pc, H, hs);
                        }
                        for (const Slice& sl : cold_slices) {
                            const Exl3Expert& e = lw.exl3_experts[sl.eid];
                            const __half* x = cx + size_t(sl.p0) * H;
                            hipError_t st = exl3_gemm(e.gate, x, cg + size_t(sl.p0) * FFN, cxr, sl.m, hs);
                            if (st == hipSuccess)
                                st = exl3_gemm(e.up, x, cu + size_t(sl.p0) * FFN, cxr, sl.m, hs);
                            if (!exl3_status(st, err)) { hipSetDevice(rt_.primary().id); return false; }
                        }
                        pf_mark(pf_ev_cgu, hs);
                        kernels::launch_swiglu(cg, cu, cg, pc * FFN, hs);
                        kernels::launch_f32_to_fp16_batch(cg, ch, pc * FFN, hs);
                        pf_mark(pf_ev_csw, hs);
                        for (const Slice& sl : cold_slices) {
                            const Exl3Expert& e = lw.exl3_experts[sl.eid];
                            hipError_t st = exl3_gemm(e.down, ch + size_t(sl.p0) * FFN, co + size_t(sl.p0) * H, cxr, sl.m, hs);
                            if (!exl3_status(st, err)) { hipSetDevice(rt_.primary().id); return false; }
                        }
                    }
                    if (exchange == ColdExchange::LocalSum) {
                        if (cold_two) hipStreamWaitEvent(hs, pf_ev_cold2_[mb], 0);
                        launch_exl3_moe_cold_reduce(co, to_d1(sh_meta_g), lay, fT, H,
                                                    to_d1(sh_moe_out + exchange_row_at(mb) * H), hs);
                    }
                    hipEventRecord(pf_ev_cold_[mb], hs);
                    // Stamp this generation's consumers so the host's next
                    // write to this pinned meta buffer waits for them.
                    hipEventRecord(pf_ev_meta_[mgen][0], hs);
                    hipEventRecord(pf_ev_meta_[mgen][1], hs2);
                    pf_mark(pf_ev_ce, hs);
                    hipSetDevice(rt_.primary().id);
                } else {
                    pf_mark(pf_ev_cs);
                    pf_mark(pf_ev_cgu);
                    pf_mark(pf_ev_csw);
                    pf_mark(pf_ev_ce);
                }

                // Legacy ASAP flushes the pending micro-batch here because its
                // single hot-output generation is about to be overwritten.
                // CASCADE gives every mb a generation-local output region, so
                // the flush is delayed until after this mb's hot launches:
                // dev1's cold tail then overlaps R9700 hot work instead of
                // exposing a wait bubble in front of it.
                if (!use_cascade) finish_pending();

                const bool staged = use_cold_copy && has_cold && !p2p_ok;
                float* hot_out_base = S.exl3_perm_out + (use_cascade ? pb * H : 0);
                if (staged) {
                    // The previous combine is queued ahead of this event. The
                    // transfer and this batch's hot GEMM use disjoint slots.
                    const hipStream_t copy_stream = pf_cold_copy_stream_;
                    hipEventRecord(pf_ev_copy_ready_[mb], ps);
                    hipStreamWaitEvent(copy_stream, pf_ev_copy_ready_[mb], 0);
                    hipStreamWaitEvent(copy_stream, pf_ev_cold_[mb], 0);
                    const float* from = to_d0(sh_perm_out + pb * H);
                    launch_exl3_moe_stage_cold_rows(from, d_hdr, H, 0, hot_out_base,
                                                   copy_stream);
                    if (cold_two) {
                        hipStreamWaitEvent(copy_stream, pf_ev_cold2_[mb], 0);
                        launch_exl3_moe_stage_cold_rows(from, d_hdr, H, 1, hot_out_base,
                                                       copy_stream);
                    }
                    hipEventRecord(pf_ev_copy_done_[mb], copy_stream);
                }

                // R9700 Hot Experts: gathered rows + outputs stay in VRAM.
                if (ph > 0 || gpu_meta) {
                    const __half* hx = S.exl3_perm_x;
                    float* hg = b_hot_inter;
                    float* hu = e_hu;
                    __half* hh = e_hh;
                    float* ho = hot_out_base;
                    // Grouped batched dispatch (gfx1201 fp8 tiled path required);
                    // per-slice launch loop kept for other arches.
                    static const bool grouped_moe =
                        rt_.primary().arch.rfind("gfx1201", 0) == 0;
                    // Fused gate+up: one prep pass over x and dual-accumulator
                    // gemm kernels — bitwise identical to the two stage calls.
                    // After the private-array scratch was eliminated from the
                    // _gu kernels it is ~8% faster on a 1024-token prefill, so
                    // it is on by default; UKA_EXL3_GU_FUSE=0 opts out.
                    static const bool gu_fuse = []() {
                        const char* e = std::getenv("UKA_EXL3_GU_FUSE");
                        return !e || e[0] != '0';
                    }();
                    if (grouped_moe) {
                        // Hot stage mode -1: kernels read pc/P/counts from hdr
                        // and self-prune, so the host needs no routing data.
                        const int mcap = pair_capacity;
                        hipError_t st;
                        if (gu_fuse) {
                            st = launch_exl3_pf_moe_stage_gu(
                                S.moe_exp, d_grp, d_path, d_hdr, -1,
                                d_ata, d_bta, d_cpa, d_fta,
                                mcap, n_exp, FFN, H,
                                reinterpret_cast<const _Float16*>(hx),
                                reinterpret_cast<_Float16*>(e_xr),
                                reinterpret_cast<_Float16*>(e_xr2), hg, hu, ps);
                        } else {
                        st = launch_exl3_pf_moe_stage(
                            S.moe_exp, d_grp, d_path, d_hdr, -1,
                            d_ata, d_bta, d_cpa, nullptr, d_fta,
                            mcap, n_exp, 0, FFN, H,
                            reinterpret_cast<const _Float16*>(hx),
                            reinterpret_cast<_Float16*>(e_xr), hg, ps);
                        if (st == hipSuccess)
                            st = launch_exl3_pf_moe_stage(
                                S.moe_exp, d_grp, d_path, d_hdr, -1,
                                d_ata, d_bta, d_cpa, nullptr, d_fta,
                                mcap, n_exp, 1, FFN, H,
                                reinterpret_cast<const _Float16*>(hx),
                                reinterpret_cast<_Float16*>(e_xr), hu, ps);
                        }
                        if (!exl3_status(st, err)) return false;
                        pf_mark(pf_ev_gu);
                        launch_exl3_moe_swiglu_rng(hg, hu, d_hdr, -1, FFN,
                                                   int(max_pairs), ps);
                        launch_exl3_moe_f32_to_fp16_rng(
                            hg, reinterpret_cast<_Float16*>(hh), d_hdr, -1,
                            FFN, int(max_pairs), ps);
                        pf_mark(pf_ev_sw);
                        st = launch_exl3_pf_moe_stage(
                            S.moe_exp, d_grp, d_path, d_hdr, -1,
                            d_ata, d_bta, d_cpa, nullptr, d_fta,
                            int(max_pairs), n_exp, 2, H, FFN,
                            reinterpret_cast<const _Float16*>(hh),
                            reinterpret_cast<_Float16*>(e_xr), ho, ps);
                        if (!exl3_status(st, err)) return false;
                    } else {
                        for (const Slice& sl : hot_slices) {
                            const Exl3Expert& e = lw.exl3_experts[sl.eid];
                            const __half* x = hx + size_t(sl.p0) * H;
                            hipError_t st = exl3_gemm(e.gate, x, hg + size_t(sl.p0) * FFN, e_xr, sl.m, ps);
                            if (st == hipSuccess)
                                st = exl3_gemm(e.up, x, hu + size_t(sl.p0) * FFN, e_xr, sl.m, ps);
                            if (!exl3_status(st, err)) return false;
                        }
                        pf_mark(pf_ev_gu);
                        kernels::launch_swiglu(hg + size_t(pc) * FFN, hu + size_t(pc) * FFN, hg + size_t(pc) * FFN, ph * FFN, ps);
                        kernels::launch_f32_to_fp16_batch(hg + size_t(pc) * FFN, hh + size_t(pc) * FFN, ph * FFN, ps);
                        pf_mark(pf_ev_sw);
                        for (const Slice& sl : hot_slices) {
                            const Exl3Expert& e = lw.exl3_experts[sl.eid];
                            hipError_t st = exl3_gemm(e.down, hh + size_t(sl.p0) * FFN, ho + size_t(sl.p0) * H, e_xr, sl.m, ps);
                            if (!exl3_status(st, err)) return false;
                        }
                    }
                } else {
                    pf_mark(pf_ev_gu);
                    pf_mark(pf_ev_sw);
                }

                pf_mark(pf_ev_hot);
                // CASCADE: only now gate the previous generation's scatter.
                // The wait is stream-ordered after this mb's hot launches, so
                // the helper's cold tail-wave overlaps primary hot GEMMs.  In
                // legacy mode the same pre-hot flush as before has already run.
                if (use_cascade) finish_pending();
                // Defer this mb's cold wait + weighted scatter: under ASAP the
                // pending record is flushed at the other mb's post-dispatch /
                // pre-hot point, so dev1's cold chain overlaps that mb's work.
                // Single-batch flushes immediately (same order as before).
                pending.mb = mb; pending.mgen = mgen; pending.layer = l;
                pending.pair_base = pb;
                pending.off = f_off; pending.T = fT;
                pending.has_cold = has_cold; pending.cold_two = cold_two;
                pending.p2p = p2p_ok;
                pending.staged = staged;
                pending.exchange = exchange;
                pending.active = true;
                if (!use_asap) finish_pending();
            } else {
            // Gather token activation rows -> contiguous per-expert slices (pinned)
            parallel_elems(0, P, [&](size_t i) {
                std::memcpy(sh_perm_x + i * H, sh_x_fp16 + size_t(pair_src[i]) * H, size_t(H) * sizeof(__half));
            });
            pf_mark(pf_ev_gat);

            // 8060S Cold Experts first (overlaps R9700 hot work); everything is UMA.
            if (pc > 0) {
                if (!rt_.has_helper()) { err = "EXL3 cold experts require the 8060S helper"; return false; }
                hipSetDevice(rt_.helper().id);
                pf_mark(pf_ev_cs);
                const __half* cx = to_d1(sh_perm_x);
                float* cg = to_d1(sh_perm_g);
                float* cu = to_d1(sh_perm_u);
                __half* ch = to_d1(sh_perm_h);
                __half* cxr = to_d1(sh_xr_c);
                float* co = to_d1(sh_perm_out);
                for (const Slice& sl : cold_slices) {
                    const Exl3Expert& e = lw.exl3_experts[sl.eid];
                    const __half* x = cx + size_t(sl.p0) * H;
                    hipError_t st = exl3_gemm(e.gate, x, cg + size_t(sl.p0) * FFN, cxr, sl.m, hs);
                    if (st == hipSuccess)
                        st = exl3_gemm(e.up, x, cu + size_t(sl.p0) * FFN, cxr, sl.m, hs);
                    if (!exl3_status(st, err)) { hipSetDevice(rt_.primary().id); return false; }
                }
                pf_mark(pf_ev_cgu, hs);
                kernels::launch_swiglu(cg, cu, cg, pc * FFN, hs);
                kernels::launch_f32_to_fp16_batch(cg, ch, pc * FFN, hs);
                pf_mark(pf_ev_csw, hs);
                for (const Slice& sl : cold_slices) {
                    const Exl3Expert& e = lw.exl3_experts[sl.eid];
                    hipError_t st = exl3_gemm(e.down, ch + size_t(sl.p0) * FFN, co + size_t(sl.p0) * H, cxr, sl.m, hs);
                    if (!exl3_status(st, err)) { hipSetDevice(rt_.primary().id); return false; }
                }
                pf_mark(pf_ev_ce, hs);
                hipSetDevice(rt_.primary().id);
            } else {
                pf_mark(pf_ev_cs);
                pf_mark(pf_ev_cgu);
                pf_mark(pf_ev_csw);
                pf_mark(pf_ev_ce);
            }

            // R9700 Hot Experts (VRAM intermediates, output into the pinned buffer)
            if (ph > 0) {
                const __half* hx = to_d0(sh_perm_x);
                float* hg = b_hot_inter;
                float* hu = e_hu;
                __half* hh = e_hh;
                float* ho = to_d0(sh_perm_out);
                for (const Slice& sl : hot_slices) {
                    const Exl3Expert& e = lw.exl3_experts[sl.eid];
                    const __half* x = hx + size_t(sl.p0) * H;
                    hipError_t st = exl3_gemm(e.gate, x, hg + size_t(sl.p0) * FFN, e_xr, sl.m, ps);
                    if (st == hipSuccess)
                        st = exl3_gemm(e.up, x, hu + size_t(sl.p0) * FFN, e_xr, sl.m, ps);
                    if (!exl3_status(st, err)) return false;
                }
                kernels::launch_swiglu(hg + size_t(pc) * FFN, hu + size_t(pc) * FFN, hg + size_t(pc) * FFN, ph * FFN, ps);
                kernels::launch_f32_to_fp16_batch(hg + size_t(pc) * FFN, hh + size_t(pc) * FFN, ph * FFN, ps);
                for (const Slice& sl : hot_slices) {
                    const Exl3Expert& e = lw.exl3_experts[sl.eid];
                    hipError_t st = exl3_gemm(e.down, hh + size_t(sl.p0) * FFN, ho + size_t(sl.p0) * H, e_xr, sl.m, ps);
                    if (!exl3_status(st, err)) return false;
                }
            }

            hipStreamSynchronize(ps);
            if (pc > 0) hipStreamSynchronize(hs);
            pf_mark(pf_ev_hot);
            // Weighted scatter-add expert outputs back to token rows (host, pinned)
            parallel_elems(0, fT, [&](size_t i) {
                float* dst = sh_moe_out + i * H;
                const auto& plist = tok_pairs[i];
                if (plist.empty()) { std::memset(dst, 0, size_t(H) * sizeof(float)); return; }
                for (size_t j = 0; j < plist.size(); ++j) {
                    const int p = plist[j];
                    const float w = pair_w[p];
                    const float* src = sh_perm_out + size_t(p) * H;
                    if (j == 0) for (int e2 = 0; e2 < H; ++e2) dst[e2] = w * src[e2];
                    else        for (int e2 = 0; e2 < H; ++e2) dst[e2] += w * src[e2];
                }
            });
            hipMemcpyAsync(b_hot_out, sh_moe_out, size_t(fT) * H * sizeof(float), hipMemcpyHostToDevice, ps);
            kernels::launch_add_fp32_to_fp32(f_sh_out, b_hot_out, fT * H, ps);
            kernels::launch_gr_write_batch(f_R, f_sh_out, f_inj, fT, H, hc, ps);
            if (b_dflash_cap) {
                const int dslot = dflash2_.tap_slot_for_layer(l);
                if (dslot >= 0) {
                    const int rskip = DFlash2Drafter::window_tail_skip(mT, m_pos0, dflash_win_floor);
                    if (rskip < mT) {
                        kernels::launch_dflash2_stream_mean(m_R + size_t(rskip) * hc_dim,
                                                            b_dflash_cap + size_t(m0 + rskip) * size_t(spec_tap_width(H)),
                                                            mT - rskip, H, dslot, spec_tap_count(), ps);
                    }
                }
            }
            }
            pf_mark(pf_ev_moe);
            } // for mb
            if (state_dump_enabled() && dump_layers_enabled()) {
                state_dump_line("pfL", pos0 + T, l, b_R, size_t(T) * hc_dim * sizeof(float));
            }
        }
        finish_pending(); // drain the last micro-batch's deferred scatter

        // DFly2 export: b_R now holds every token's final-layer streams for
        // this chunk — write records before the next chunk overwrites scratch.
        if (dfly2_exporter_ &&
            !dfly2_export_range(pos0, token_ids.data() + offset, T, b_R, ps, err)) {
            return false;
        }

        // If DFlash2 is loaded, commit captured 5-layer hidden states within the 2048 sliding window!
        if (dflash2_.is_loaded() && b_dflash_cap) {
            const int remaining_after = n_tot - (offset + T);
            if (remaining_after < DFlash2Drafter::kSlidingWindow) {
                if (!dflash2_.commit_window(b_dflash_cap, T, pos0, dflash_win_floor, ps, err)) {
                    return false;
                }
                if (d_dflash_cap_) {
                    // Preserve the last committed token's 5-tap hidden capture in
                    // the canonical decode buffer; the batched prefill buffer is
                    // scratch and is overwritten by the next chunk/request.
                    hipMemcpyAsync(d_dflash_cap_, b_dflash_cap + size_t(T - 1) * size_t(spec_tap_width(H)),
                                   size_t(spec_tap_width(H)) * sizeof(float), hipMemcpyDeviceToDevice, ps);
                }
            }
        }

        // If MTP is loaded, sync MTP's KV cache on prompt tokens [offset .. offset + T - 1]
        if (mtp_.is_loaded()) {
            const int sync_end = (offset + T < n_tot) ? T : (T - 1);
            if (sync_end > 0) {
                if (!mtp_.prefill_kv_batch(token_ids.data() + offset + 1, b_R, pos0, sync_end, ps, err)) {
                    return false;
                }
            }
        }

        cur_pos_ += T;
        const size_t hist_base = cached_tokens_.size();
        cached_tokens_.insert(cached_tokens_.end(), token_ids.begin() + offset, token_ids.begin() + offset + T);
        hist_note_appended(hist_base, T);
        if (dfork_.params().jp_graft.enabled)
            dfork_.pmi().add_tokens(token_ids.data() + offset, T);

        if (suffix_drafter_) suffix_drafter_->append_tokens(token_ids.data() + offset, T);
        maybe_save_aligned_prefill_checkpoint(abs_end_pos, false);

        // On the final chunk, copy the last token's R[4, H] into d_R_ and run LM Head -> Argmax/Sample!
        if (offset + T >= n_tot) {
            hipMemcpyAsync(d_R_, b_R + size_t(T - 1) * hc_dim, size_t(hc_dim) * sizeof(float), hipMemcpyDeviceToDevice, ps);
            if (lmhead_decode_fused()) hist_flush(ps); // fused argmax reads d_tok_hist_ inside the lm head
            if (graphs_ready_ && !dfly2_exporter_) {
                hipGraphLaunch(lm_graph_, ps);
            } else {
                record_lm_head(ps);
            }
            hipStreamSynchronize(ps);
            if (!lm_head_record_fused_ && use_host_sampling()) {
                next_token = sample_from_logits(d_logits_, static_cast<int>(tok_.vocab_size()), ps);
            } else {
                next_token = *s_next_tok_;
            }
            if (state_dump_enabled()) {
                state_dump_line("pfR", n_tot, -2, b_R + size_t(T - 1) * hc_dim, size_t(hc_dim) * sizeof(float));
                std::fprintf(stderr, "[sd] prefill_end tok=%d\n", next_token);
                std::fflush(stderr);
            }
        }
    }

    // All pending combines have completed. Decode only needs the primary
    // and helper inference streams.
    free_prefill_cold_copy();

    if (prof) {
        std::vector<double> d;
        for (size_t i = 1; i < pf_rt_ts.size(); ++i) d.push_back(pf_rt_ts[i] - pf_rt_ts[i - 1]);
        std::sort(d.begin(), d.end());
        double sum = 0;
        for (double v : d) sum += v;
        std::fprintf(stderr,
                     "[pf-prof] layers=%zu gpu-rate ms/layer: avg=%.2f p50=%.2f "
                     "min=%.2f max=%.2f | host: wait=%.0fms bucket=%.0fms meta=%.0fms "
                     "| tasks/layer: A=%.0f B=%.0f C=%.0f/F=%.0f cB=%.0f cC=%.0f cT=%.0f/cF=%.0f\n",
                     pf_rt_ts.size(), d.empty() ? 0.0 : sum / d.size(),
                     d.empty() ? 0.0 : d[d.size() / 2], d.empty() ? 0.0 : d.front(),
                     d.empty() ? 0.0 : d.back(), pf_host_wait, pf_host_bucket,
                     pf_host_meta,
                     pf_rt_ts.empty() ? 0.0 : double(pf_nA) / pf_rt_ts.size(),
                     pf_rt_ts.empty() ? 0.0 : double(pf_nB) / pf_rt_ts.size(),
                     pf_rt_ts.empty() ? 0.0 : double(pf_nC) / pf_rt_ts.size(),
                     pf_rt_ts.empty() ? 0.0 : double(pf_nF) / pf_rt_ts.size(),
                     pf_rt_ts.empty() ? 0.0 : double(pf_nBc) / pf_rt_ts.size(),
                     pf_rt_ts.empty() ? 0.0 : double(pf_nCc) / pf_rt_ts.size(),
                     pf_rt_ts.empty() ? 0.0 : double(pf_nCt) / pf_rt_ts.size(),
                     pf_rt_ts.empty() ? 0.0 : double(pf_nFc) / pf_rt_ts.size());
        // GPU segment breakdown: half1 (attn/gdn+hcw), hc2+router, moe end.
        hipStreamSynchronize(ps);
        auto seg = [](const std::vector<hipEvent_t>& a, const std::vector<hipEvent_t>& b,
                      size_t off) {
            std::vector<float> v;
            for (size_t i = off; i < a.size() && i < b.size(); ++i) {
                float ms = 0;
                if (hipEventElapsedTime(&ms, a[i - off], b[i]) == hipSuccess)
                    v.push_back(ms);
            }
            double s = 0;
            for (float x : v) s += x;
            return v.empty() ? 0.0 : s / v.size();
        };
        std::fprintf(stderr,
                     "[pf-prof] gpu ms/layer: half1=%.2f hc2+rt=%.2f sh+inj=%.2f gat=%.2f gu=%.2f sw=%.2f down=%.2f cwait+scat=%.2f | cold(hs)=%.2f cgu=%.2f csw=%.2f cdn=%.2f\n",
                     seg(pf_ev_moe, pf_ev_h1, 1), seg(pf_ev_h1, pf_ev_rt, 0),
                     seg(pf_ev_rt, pf_ev_sh, 0), seg(pf_ev_sh, pf_ev_gat, 0),
                     seg(pf_ev_gat, pf_ev_gu, 0), seg(pf_ev_gu, pf_ev_sw, 0),
                     seg(pf_ev_sw, pf_ev_hot, 0), seg(pf_ev_hot, pf_ev_cw, 0),
                     seg(pf_ev_cs, pf_ev_ce, 0), seg(pf_ev_cs, pf_ev_cgu, 0),
                     seg(pf_ev_cgu, pf_ev_csw, 0), seg(pf_ev_csw, pf_ev_ce, 0));
        std::fprintf(stderr, "[pf-prof] scat+tail=%.2f\n",
                     seg(pf_ev_cw, pf_ev_moe, 0));
        auto flush_seg = [](const std::vector<hipEvent_t>& a,
                            const std::vector<hipEvent_t>& b) {
            double sum = 0;
            int n = 0;
            for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
                float ms = 0;
                if (hipEventElapsedTime(&ms, a[i], b[i]) == hipSuccess) {
                    sum += ms;
                    ++n;
                }
            }
            return n ? sum / n : 0.0;
        };
        std::fprintf(stderr,
                     "[pf-prof] pending-flush ms: exposed-cold-wait=%.3f scatter+write=%.3f flushes=%zu\n",
                     flush_seg(pf_ev_cw_start, pf_ev_cw),
                     flush_seg(pf_ev_cw, pf_ev_scat_done), pf_ev_cw.size());
        for (auto e : pf_ev_cw_start) hipEventDestroy(e);
        for (auto e : pf_ev_cw) hipEventDestroy(e);
        for (auto e : pf_ev_scat_done) hipEventDestroy(e);
        for (auto e : pf_ev_h1) hipEventDestroy(e);
        for (auto e : pf_ev_rt) hipEventDestroy(e);
        for (auto e : pf_ev_moe) hipEventDestroy(e);
        for (auto e : pf_ev_sh) hipEventDestroy(e);
        for (auto e : pf_ev_gat) hipEventDestroy(e);
        for (auto e : pf_ev_hot) hipEventDestroy(e);
        for (auto e : pf_ev_cs) hipEventDestroy(e);
        for (auto e : pf_ev_ce) hipEventDestroy(e);
        for (auto e : pf_ev_cgu) hipEventDestroy(e);
        for (auto e : pf_ev_csw) hipEventDestroy(e);
        for (auto e : pf_ev_gu) hipEventDestroy(e);
        for (auto e : pf_ev_sw) hipEventDestroy(e);
    }
    return true;
}

// ============================================================================
// MTP Speculative Decoding (100% R9700-resident drafter + lossless verification)
// ============================================================================

void UkaEngine::destroy_verify_graphs() {
    for (int t = 0; t <= kMaxVerifyT; ++t) {
        auto& gs = v_graphs_[t];
        for (int p = 0; p < 2; ++p) {
            for (auto g : gs.pre[p]) if (g) hipGraphExecDestroy(g);
            gs.pre[p].clear();
            for (auto g : gs.sh[p]) if (g) hipGraphExecDestroy(g);
            gs.sh[p].clear();
        }
        if (gs.lm) { hipGraphExecDestroy(gs.lm); gs.lm = nullptr; }
        gs.ready = false;
        gs.lm_fused = false;
    }
}

void UkaEngine::free_verify_scratch() {
    destroy_verify_graphs();
    if (gdn_commit_stream_) {
        hipStreamSynchronize(gdn_commit_stream_);
        hipStreamDestroy(gdn_commit_stream_);
        gdn_commit_stream_ = nullptr;
    }
    if (ev_gdn_commit_) { hipEventDestroy(ev_gdn_commit_); ev_gdn_commit_ = nullptr; }
    if (ev_gdn_pre_)    { hipEventDestroy(ev_gdn_pre_);    ev_gdn_pre_ = nullptr; }
    gdn_parity_ = 0;
    parity_pool_ = false;
    if (!verify_ready_ && verify_vram_allocs_.empty()) return;
    if (rt_.has_helper()) {
        hipSetDevice(rt_.helper().id);
        if (vc_inter_)   { hipFree(vc_inter_);   vc_inter_ = nullptr; }
        if (vc_out_f32_) { hipFree(vc_out_f32_); vc_out_f32_ = nullptr; }
    }
    if (rt_.primary().id >= 0) {
        hipSetDevice(rt_.primary().id);
        for (void* p : verify_vram_allocs_) hipFree(p);
    }
    verify_vram_allocs_.clear();
    gdn_state_snap_.clear();
    gdn_conv_snap_.clear();
    v_gdn_qkv_.clear();
    v_gdn_h_.clear();
    v_gdn_gate_.clear();
    v_gdn_beta_.clear();
    v_gdn_exp_.clear();
    v_tree_gdn_ = nullptr;
    v_ple_hist_ = nullptr;
    v_qsa_anc_k_ = v_qsa_anc_v_ = nullptr;
    v_qsa_anc_k8_ = v_qsa_anc_v8_ = nullptr;
    v_qsa_anc_ks_ = v_qsa_anc_vs_ = nullptr;
    v_qsa_rk_.clear();
    v_qsa_rv_.clear();
    v_idx_qk_.clear();
    v_idx_q16_ = nullptr;
    v_idx_tiles_ = nullptr;
    v_tree_gather_ = nullptr;
    vs_path_ = nullptr;
    vs_posids_ = nullptr;
    vs_commit_pos_ = nullptr;
    tree_ready_ = false;
    v_shared_.free();
    vs_d0_ = vs_d1_ = nullptr;
    verify_ready_ = false;
}

bool UkaEngine::init_verify_scratch(int graph_T, std::string& err) {
    if (verify_ready_) {
        if (graph_T >= 1 && graph_T <= kMaxVerifyT && !v_graphs_[graph_T].ready) {
            build_verify_graphs(graph_T);
        }
        return true;
    }

    const auto& cfg = model_.config();
    const int H        = static_cast<int>(cfg.embedding_length);
    const int FFN      = static_cast<int>(cfg.expert_ffn_length);
    const int hc       = static_cast<int>(cfg.hc_count);
    const int hc_dim   = H * hc;
    const int hc_lr    = static_cast<int>(cfg.hc_low_rank);
    const int k_used   = static_cast<int>(cfg.expert_used_count);
    const int n_exp    = static_cast<int>(cfg.expert_count);
    const int n_layers = static_cast<int>(cfg.block_count);
    const int max_T    = kMaxVerifyT;
    const size_t max_pairs = size_t(max_T) * k_used;

    hipSetDevice(rt_.primary().id);
    auto alloc_v = [&](auto*& p, size_t cnt) -> bool {
        return alloc_vram(p, cnt, verify_vram_allocs_, err);
    };

    gdn_state_snap_.assign(n_layers, nullptr);
    gdn_conv_snap_.assign(n_layers, nullptr);
    v_gdn_qkv_.assign(n_layers, nullptr);
    v_gdn_h_.assign(n_layers, nullptr);
    v_gdn_gate_.assign(n_layers, nullptr);
    v_gdn_beta_.assign(n_layers, nullptr);
    v_gdn_exp_.assign(n_layers, nullptr);
    v_qsa_rk_.assign(n_layers, nullptr);
    v_qsa_rv_.assign(n_layers, nullptr);
    v_idx_qk_.assign(n_layers, nullptr);

    for (int l = 0; l < n_layers; ++l) {
        if (!layers_[l].is_qsa) {
            if (!alloc_v(gdn_state_snap_[l], size_t(cfg.ssm_state_size) * cfg.ssm_time_step_rank * cfg.ssm_state_size) ||
                !alloc_v(gdn_conv_snap_[l],  size_t(gdn_width_) * (cfg.ssm_conv_kernel - 1)) ||
                !alloc_v(v_gdn_qkv_[l],      size_t(max_T) * gdn_width_) ||
                !alloc_v(v_gdn_h_[l],        size_t(max_T) * gdn_width_) ||
                !alloc_v(v_gdn_gate_[l],     size_t(max_T) * cfg.ssm_time_step_rank) ||
                !alloc_v(v_gdn_beta_[l],     size_t(max_T) * cfg.ssm_time_step_rank) ||
                !alloc_v(v_gdn_exp_[l], size_t(max_T) * 3 * cfg.ssm_inner_size)) {
                free_verify_scratch();
                return false;
            }
        } else {
            // Raw per-layer K/V for the tree commit's re-append: vb_kraw_/vb_vraw_
            // are layer-shared, so persisting per layer is required.
            if (!alloc_v(v_qsa_rk_[l], size_t(max_T) * cfg.head_count_kv * cfg.key_length) ||
                !alloc_v(v_qsa_rv_[l], size_t(max_T) * cfg.head_count_kv * cfg.key_length) ||
                (layers_[l].has_indexer &&
                 !alloc_v(v_idx_qk_[l], size_t(max_T) * (cfg.indexer_head_count + 1) * cfg.indexer_key_length))) {
                free_verify_scratch();
                return false;
            }
        }
    }

    if (!alloc_v(ple_hist_snap_, size_t(hc_dim) * 9) ||
        !alloc_v(v_ple_norm_,    size_t(max_T) * hc_dim) ||
        !alloc_v(v_R_out_,       size_t(max_T) * hc_dim) ||
        !alloc_v(v_dflash_cap_,  size_t(max_T) * size_t(spec_tap_width(H))) ||
        !alloc_v(mtp_R_chain_,   size_t(hc_dim)) ||
        !alloc_v(v_logits_,      size_t(max_T) * tok_.vocab_size()) ||
        !alloc_v(vb_toks_,       max_T) ||
        !alloc_v(vb_R_,          size_t(max_T) * hc_dim) ||
        !alloc_v(vb_xn_,         size_t(max_T) * hc_dim) ||
        !alloc_v(vb_lo_,         size_t(max_T) * hc_lr) ||
        !alloc_v(vb_gate_hc_,    size_t(max_T) * hc_dim) ||
        !alloc_v(vb_mixed_,      size_t(max_T) * H) ||
        !alloc_v(vb_bout_,       size_t(max_T) * H) ||
        !alloc_v(vb_inj_,        size_t(max_T) * hc) ||
        !alloc_v(vb_qkv_,        size_t(max_T) * gdn_width_) ||
        !alloc_v(vb_h_,          size_t(max_T) * gdn_width_) ||
        !alloc_v(vb_z_,          size_t(max_T) * cfg.ssm_inner_size) ||
        !alloc_v(vb_y_,          size_t(max_T) * cfg.ssm_inner_size) ||
        !alloc_v(vb_alpha_,      size_t(max_T) * cfg.ssm_time_step_rank) ||
        !alloc_v(vb_beta_,       size_t(max_T) * cfg.ssm_time_step_rank) ||
        !alloc_v(vb_ggate_,      size_t(max_T) * cfg.ssm_time_step_rank) ||
        !alloc_v(vb_qfull_,      size_t(max_T) * cfg.head_count * 2 * cfg.key_length) ||
        !alloc_v(vb_qfp16_,      size_t(max_T) * cfg.head_count * cfg.key_length) ||
        !alloc_v(vb_kraw_,       size_t(max_T) * cfg.head_count_kv * cfg.key_length) ||
        !alloc_v(vb_vraw_,       size_t(max_T) * cfg.head_count_kv * cfg.value_length) ||
        !alloc_v(vb_attn_,       size_t(max_T) * cfg.head_count * cfg.value_length) ||
        !alloc_v(vb_qsa_part_o_, size_t(max_T) * kernels::kVerifyQsaSplits * cfg.head_count * cfg.value_length) ||
        !alloc_v(vb_qsa_part_m_, size_t(max_T) * kernels::kVerifyQsaSplits * cfg.head_count) ||
        !alloc_v(vb_qsa_part_l_, size_t(max_T) * kernels::kVerifyQsaSplits * cfg.head_count) ||
        !alloc_v(vb_xfp16_,      size_t(max_T) * H) ||
        !alloc_v(vb_xq8_1_,      size_t(max_T) * (H / 32)) ||
        !alloc_v(vb_ple_emb_,    size_t(max_T) * H) ||
        !alloc_v(vb_ple_key_,    size_t(max_T) * hc_dim) ||
        !alloc_v(vb_ple_qry_,    size_t(max_T) * hc_dim) ||
        !alloc_v(vb_ple_val_,    size_t(max_T) * H) ||
        !alloc_v(vb_ple_g_,      size_t(max_T) * hc) ||
        !alloc_v(vb_ple_gated_,  size_t(max_T) * hc_dim) ||
        !alloc_v(vb_ple_norm_,   size_t(max_T) * hc_dim) ||
        !alloc_v(vb_rlogits_,    size_t(max_T) * n_exp) ||
        !alloc_v(vb_sh_g_,       size_t(max_T) * FFN) ||
        !alloc_v(vb_sh_u_,       size_t(max_T) * FFN) ||
        !alloc_v(vb_sh_out_,     size_t(max_T) * H) ||
        !alloc_v(vb_hot_inter_,  max_pairs * FFN) ||
        !alloc_v(vb_hot_out_,    size_t(max_T) * H) ||
        !alloc_v(vb_hot_meta_,   1) ||
        !alloc_v(vb_gdn_ctr_,    size_t(cfg.ssm_time_step_rank))) {
        free_verify_scratch();
        return false;
    }

    // Fused GDN verify path (UKA_NO_GDN_VERIFY_FUSE=1 -> unfused A/B fallback)
    gdn_vfuse_ = std::getenv("UKA_NO_GDN_VERIFY_FUSE") == nullptr;

    // Parity State Pool (UKA_NO_PARITY_POOL=1 -> legacy snapshot/restore). The
    // commit stream carries the async partial-accept replay, overlapped with
    // the next draft on the primary stream.
    parity_pool_ = std::getenv("UKA_NO_PARITY_POOL") == nullptr;
    if (parity_pool_ && !gdn_commit_stream_) {
        if (hipStreamCreate(&gdn_commit_stream_) != hipSuccess) {
            gdn_commit_stream_ = nullptr;
            parity_pool_ = false;
        } else {
            hipEventCreateWithFlags(&ev_gdn_commit_, hipEventDisableTiming);
            hipEventCreateWithFlags(&ev_gdn_pre_,    hipEventDisableTiming);
        }
    }

    if (!v_shared_.alloc(4 * 1024 * 1024, err)) { free_verify_scratch(); return false; }
    hipSetDevice(rt_.primary().id);
    hipHostGetDevicePointer(&vs_d0_, v_shared_.host_ptr, 0);
    if (rt_.has_helper()) {
        hipSetDevice(rt_.helper().id);
        hipHostGetDevicePointer(&vs_d1_, v_shared_.host_ptr, 0);
        hipMalloc(&vc_inter_, max_pairs * FFN * sizeof(float));
        hipMalloc(&vc_out_f32_, size_t(max_T) * H * sizeof(float));
        alloc_fill_memset(vc_inter_, max_pairs * FFN * sizeof(float), "vc_inter");
        alloc_fill_memset(vc_out_f32_, size_t(max_T) * H * sizeof(float), "vc_out");
        alloc_log(vc_inter_, max_pairs * FFN * sizeof(float), "vc_inter");
        alloc_log(vc_out_f32_, size_t(max_T) * H * sizeof(float), "vc_out_f32");
        hipSetDevice(rt_.primary().id);
    }

    uint8_t* psp = static_cast<uint8_t*>(v_shared_.host_ptr);
    auto ptake = [&](size_t bytes) -> void* {
        void* p = psp;
        psp += (bytes + 63) & ~size_t(63);
        return p;
    };
    vs_x_fp16_    = static_cast<__half*>(ptake(size_t(kMaxVerifyT) * H * sizeof(__half)));
    vs_x_q8_1_    = static_cast<BlockQ8_1*>(ptake(size_t(kMaxVerifyT) * (H / 32) * sizeof(BlockQ8_1)));
    vs_cold_fp16_ = static_cast<__half*>(ptake(size_t(kMaxVerifyT) * H * sizeof(__half)));
    vs_rids_      = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    vs_rw_        = static_cast<float*>(ptake(max_pairs * sizeof(float)));
    if (device_moe_decode_) {
        const size_t routes = size_t(n_layers) * max_pairs;
        vs_verify_router_ids_ = static_cast<int32_t*>(ptake(routes * sizeof(int32_t)));
        vs_verify_router_weights_ = static_cast<float*>(ptake(routes * sizeof(float)));
    }
    vs_cgate_     = static_cast<const void**>(ptake(size_t(n_exp) * sizeof(void*)));
    vs_cup_       = static_cast<const void**>(ptake(size_t(n_exp) * sizeof(void*)));
    vs_cdown_     = static_cast<const void**>(ptake(size_t(n_exp) * sizeof(void*)));
    vs_coff_      = static_cast<int32_t*>(ptake(size_t(n_exp + 1) * sizeof(int32_t)));
    vs_ctok_      = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    vs_cw_        = static_cast<float*>(ptake(max_pairs * sizeof(float)));
    vs_hot_meta_  = static_cast<VerifyHotMeta*>(ptake(sizeof(VerifyHotMeta)));
    vs_ple_host_  = static_cast<float*>(ptake(size_t(kMaxVerifyT) * H * sizeof(float)));
    vs_preds_     = static_cast<int32_t*>(ptake(size_t(kMaxVerifyT) * sizeof(int32_t)));
    vs_pos0_      = static_cast<int32_t*>(ptake(sizeof(int32_t)));
    vs_path_      = static_cast<int32_t*>(ptake(size_t(kMaxVerifyT) * sizeof(int32_t)));
    vs_hs_out_    = static_cast<int32_t*>(ptake(64));
    vs_posids_    = static_cast<int32_t*>(ptake(size_t(kMaxVerifyT) * sizeof(int32_t)));
    vs_commit_pos_ = static_cast<int32_t*>(ptake(size_t(kMaxVerifyT) * sizeof(int32_t)));
    vs_parent_    = static_cast<int32_t*>(ptake(size_t(kMaxVerifyT) * sizeof(int32_t)));
    vs_anc_path_  = static_cast<int32_t*>(ptake(size_t(kMaxVerifyT) * kMaxTreeNodes * sizeof(int32_t)));

    verify_ready_ = true;
    build_verify_graphs(graph_T);

    // HybridSpec router-boundary adaptive verify (UKA_HYBRID_SPEC=1; default
    // OFF leaves the verify path bit-identical — no decide kernel launch, no
    // row bound change). EXL3 linear verify only.
    {
        const char* hs_env = std::getenv("UKA_HYBRID_SPEC");
        hybridspec_ = exl3_ && hs_env && hs_env[0] == '1';
    }
    if (hybridspec_) {
        const ExpertSet hot_mask = hot_resident_mask();
        hybridspec_ctl_.set_hot_mask(hot_mask);
        hybridspec_ctl_.reset();
        if (const char* e = std::getenv("UKA_HS_ROUND_MS"))   hybridspec_ctl_.cost.round_fixed_ms = float(std::atof(e));
        if (const char* e = std::getenv("UKA_HS_ROW_MS"))     hybridspec_ctl_.cost.row_fixed_ms   = float(std::atof(e));
        if (const char* e = std::getenv("UKA_HS_TRELLIS_MS")) hybridspec_ctl_.cost.trellis_ms     = float(std::atof(e));
        if (const char* e = std::getenv("UKA_HS_EXPERT_MB"))  hybridspec_ctl_.cost.expert_bytes   = float(std::atof(e)) * 1048576.0f;
        std::fprintf(stderr, "[uka] hybridspec router-prune ON (hot_ids=%d, hot=%.4fms cold=%.4fms row=%.3fms round=%.2fms)\n",
                     hot_mask.popcount(), hybridspec_ctl_.cost.hot_ms(), hybridspec_ctl_.cost.cold_ms(),
                     hybridspec_ctl_.cost.row_fixed_ms, hybridspec_ctl_.cost.round_fixed_ms);
    }
    return true;
}

bool UkaEngine::load_mtp(const std::string& mtp_gguf_path, int n_draft, std::string& err) {
    mtp_n_draft_ = std::max(1, std::min(kMaxVerifyT - 1, n_draft));
    if (!mtp_.load(mtp_gguf_path, model_.config(), max_seq_,
                   w_token_embd_.ptr, w_output_.type, w_output_.ptr,
                   static_cast<int>(tok_.vocab_size()), rt_.primary().id, err)) {
        return false;
    }
    if (d_ban_mask_) mtp_.set_ban_mask(d_ban_mask_, ban_penalty_, rt_.primary_stream());
    return init_verify_scratch(mtp_n_draft_ + 1, err);
}

namespace {

// Decode valid UTF-8 string into Unicode code points (returns false on invalid UTF-8 / partial byte tokens)
bool utf8_to_codepoints(const std::string& s, std::vector<uint32_t>& out) {
    out.clear();
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        const uint8_t c = static_cast<uint8_t>(s[i]);
        if (c < 0x80u) {
            out.push_back(c);
            ++i;
        } else if ((c & 0xE0u) == 0xC0u && i + 1 < n) {
            const uint8_t c1 = static_cast<uint8_t>(s[i + 1]);
            if ((c1 & 0xC0u) != 0x80u) return false;
            out.push_back(((c & 0x1Fu) << 6) | (c1 & 0x3Fu));
            i += 2;
        } else if ((c & 0xF0u) == 0xE0u && i + 2 < n) {
            const uint8_t c1 = static_cast<uint8_t>(s[i + 1]);
            const uint8_t c2 = static_cast<uint8_t>(s[i + 2]);
            if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u) return false;
            out.push_back(((c & 0x0Fu) << 12) | ((c1 & 0x3Fu) << 6) | (c2 & 0x3Fu));
            i += 3;
        } else if ((c & 0xF8u) == 0xF0u && i + 3 < n) {
            const uint8_t c1 = static_cast<uint8_t>(s[i + 1]);
            const uint8_t c2 = static_cast<uint8_t>(s[i + 2]);
            const uint8_t c3 = static_cast<uint8_t>(s[i + 3]);
            if ((c1 & 0xC0u) != 0x80u || (c2 & 0xC0u) != 0x80u || (c3 & 0xC0u) != 0x80u) return false;
            out.push_back(((c & 0x07u) << 18) | ((c1 & 0x3Fu) << 12) | ((c2 & 0x3Fu) << 6) | (c3 & 0x3Fu));
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

} // namespace

bool UkaEngine::configure_zh_filter(bool hard_ban, bool use_jis2013, std::string& err) {
    const uint32_t V = tok_.vocab_size();
    if (V == 0) { err = "Tokenizer not loaded"; return false; }

    // Curated Chinese-only function words / discourse particles (zero overlap with normal Japanese!)
    static const std::unordered_set<std::string> kZhOnlyWords = {
        "可以", "一个", "的一", "了一", "是一", "没有", "就是", "不是", "什么", "如果",
        "但是", "所以", "怎么", "为什么", "这里", "那里", "我们", "你们", "他们", "它们",
        "因为", "或者", "而且", "已经", "还是", "这个", "那个", "这些", "那些", "这样",
        "那样", "只有", "只要", "虽然", "不过", "然后", "接着", "比如", "例如", "以及",
        "关于", "对于", "应该", "必须", "不能", "不会", "不用", "吗", "呢", "吧", "啊",
        "呀", "哦", "嗯", "呗", "啦", "这", "那", "哪", "谁", "怎", "啥", "咱", "您",
        "并且", "因此", "从而", "于是", "既然", "即使", "尽管", "无论", "不管", "除非",
        "除了", "另外", "此外", "同时", "首先", "其次", "最后", "总之", "的话", "一下",
        "一些", "一种", "一般", "一直", "一定", "一起", "一边", "一共", "知道", "觉得",
        "认为", "希望", "想要", "需要", "东西", "时候", "地方", "问题", "办法", "意思"
    };

    std::vector<uint8_t> h_mask(V, 0);
    std::vector<uint32_t> cps;
    int n_non_jis = 0, n_zh_word = 0;

    for (uint32_t id = 0; id < V; ++id) {
        if (id >= 248000u) continue; // Never ban Qwen special/control tokens!
        const std::string s = tok_.decode(static_cast<int32_t>(id));
        if (s.empty()) continue;
        if (kZhOnlyWords.count(s)) {
            h_mask[id] = 1;
            ++n_zh_word;
            continue;
        }
        if (!utf8_to_codepoints(s, cps)) continue;
        for (uint32_t cp : cps) {
            if (is_cjk_ideograph(cp) && !is_jis_cjk(cp, use_jis2013)) {
                h_mask[id] = 1;
                ++n_non_jis;
                break;
            }
        }
    }

    hipSetDevice(rt_.primary().id);
    if (!d_ban_mask_) {
        if (!alloc_vram(d_ban_mask_, V, vram_allocs_, err)) return false;
    }
    hipMemcpy(d_ban_mask_, h_mask.data(), V, hipMemcpyHostToDevice);
    h_ban_mask_ = std::move(h_mask);
    ban_penalty_ = hard_ban ? -1e30f : -8.0f;

    // Rebuild LM Head HIP Graph & any active Verify / MTP graphs with the new ban mask!
    rebuild_lm_graphs();
    if (mtp_.is_loaded()) mtp_.set_ban_mask(d_ban_mask_, ban_penalty_, rt_.primary_stream());
    if (dflash2_.is_loaded()) dflash2_.set_ban_mask(d_ban_mask_, ban_penalty_);

    std::fprintf(stderr, "[uka] Chinese token filter ON (%s, %s, penalty=%s): %d non-JIS + %d zh-words = %d/%u tokens\n",
                 hard_ban ? "HARD" : "SOFT",
                 use_jis2013 ? "JIS X 0213" : "JIS X 0208",
                 hard_ban ? "-inf" : "-8.0",
                 n_non_jis, n_zh_word, n_non_jis + n_zh_word, V);
    return true;
}

bool UkaEngine::load_dflash2(const std::string& dflash2_dir, int n_draft, std::string& err, bool use_cjk64k) {
    dflash2_n_draft_ = std::max(1, std::min(15, n_draft));
    dflash2_burst_streak_ = 0;
    if (!dflash2_.load(dflash2_dir,
                       w_token_embd_.ptr, w_token_embd_.type, w_output_.type, w_output_.ptr,
                       static_cast<int>(tok_.vocab_size()), rt_.primary().id, err,
                       static_cast<int>(model_.config().embedding_length))) {
        return false;
    }
    dflash2_n_draft_ = std::min(dflash2_n_draft_, dflash2_.max_draft_tokens());
    if (!exl3_ && w_token_embd_.type != TensorType::Q8_0 && w_token_embd_.type != TensorType::Q5_K) {
        err = "DFlash2 GGUF embedding supports Q8_0 or Q5_K token_embd.weight";
        return false;
    }
    if (const char* dir = std::getenv("UKA_PREFIX_DISK_DIR"); dir && *dir) {
        ckpt_dflash_file_ = dflash2_dir.ends_with(".safetensors") ? dflash2_dir :
            (std::filesystem::path(dflash2_dir) / "model.safetensors").string();
    }
    if (d_ban_mask_) dflash2_.set_ban_mask(d_ban_mask_, ban_penalty_);
    if (exl3_) {
        // Rebind the drafter's embedding gather + shared LM head to the EXL3
        // BF16 table and Trellis matrix.
        if (!dflash2_.bind_exl3_main(static_cast<const uint16_t*>(w_token_embd_.ptr), w_output_.matrix, err)) {
            return false;
        }
    }
    // Canonical single-token hidden-tap buffer. Prefill/verify copy the last
    // committed row here as well, making it persistent DFlash2 state rather
    // than per-path scratch; checkpoints snapshot and restore it.
    if (!d_dflash_cap_ && !alloc_vram(d_dflash_cap_, size_t(spec_tap_width(static_cast<int>(model_.config().embedding_length))), vram_allocs_, err)) {
        return false;
    }

    // Build cjk64k gathered draft vocabulary (65,536 rows: ASCII/English/code + Kana + JIS X 0213 + control tokens)!
    // (EXL3 uses the full-vocab Trellis head — a gathered vocab would misalign the selector.)
    if (use_cjk64k && !exl3_ && w_output_.type == TensorType::UKA_Q8) {
        const uint32_t V = tok_.vocab_size();
        constexpr size_t kTarget = 65536;
        std::vector<uint8_t> selected(V, 0);
        std::vector<uint32_t> ids;
        ids.reserve(kTarget);
        auto add_id = [&](uint32_t id) {
            if (id < V && !selected[id] && ids.size() < kTarget) {
                selected[id] = 1;
                ids.push_back(id);
            }
        };

        // 1. All special/control tokens (including <think>, </think>, <|im_end|>, etc.)
        for (uint32_t id = 248000u; id < V; ++id) add_id(id);

        // 2. All pure ASCII / English / code + Hiragana / Katakana / CJK punctuation / JIS X 0213 kanji
        std::vector<uint32_t> cps;
        std::vector<uint32_t> ascii_ids, kana_ids, jis_kanji_ids;
        for (uint32_t id = 0; id < 248000u; ++id) {
            const std::string s = tok_.decode(static_cast<int32_t>(id));
            if (s.empty()) continue;
            if (!utf8_to_codepoints(s, cps)) {
                if (id < 256u) ascii_ids.push_back(id);
                continue;
            }
            bool all_ascii = true, has_kana_or_jp_punct = false, has_cjk = false, all_jis_cjk = true;
            for (uint32_t cp : cps) {
                if (cp >= 0x80u) all_ascii = false;
                if ((cp >= 0x3000u && cp <= 0x30FFu) || (cp >= 0xFF00u && cp <= 0xFFEFu)) has_kana_or_jp_punct = true;
                if (is_cjk_ideograph(cp)) {
                    has_cjk = true;
                    if (!is_jis_cjk(cp, true)) all_jis_cjk = false;
                }
            }
            if (all_ascii) ascii_ids.push_back(id);
            else if (has_kana_or_jp_punct && (!has_cjk || all_jis_cjk)) kana_ids.push_back(id);
            else if (has_cjk && all_jis_cjk) jis_kanji_ids.push_back(id);
        }
        // Priority: Kana/JP-punct (~5.5K) -> JIS X 0213 Kanji (~25K) -> top ASCII/English/Code (~35K)
        for (uint32_t id : kana_ids) add_id(id);
        for (uint32_t id : jis_kanji_ids) add_id(id);
        for (uint32_t id : ascii_ids) add_id(id);
        for (uint32_t id = 0; id < V && ids.size() < kTarget; ++id) add_id(id);

        std::sort(ids.begin(), ids.end());
        std::string gerr;
        if (!dflash2_.configure_vocab_gather(ids, rt_.primary_stream(), gerr)) {
            std::fprintf(stderr, "[uka-dflash2] Warning: cjk64k vocab gather fallback to full vocab (%s)\n", gerr.c_str());
        }
    }

    if (!init_verify_scratch(dflash2_n_draft_ + 1, err)) return false;
    // Pre-build HIP graphs for adaptive verify sizes T in {2, 3, 4, 6, 8, 12, 16} (supports Burst-15!)
    for (int t : {2, 3, 4, 6, 8, 12, 16}) {
        if (t <= dflash2_n_draft_ + 1 && !v_graphs_[t].ready) build_verify_graphs(t);
    }

    // Optional DForkTree speculative decoding: UKA_TREE_SPEC=1 or explicit
    // UKA_TREE_EVICT=1 enables it; UKA_TREE_NODES sets the node budget (default 8).
    const bool tree_spec_env = std::getenv("UKA_TREE_SPEC") != nullptr;
    const bool evict_auto_env = std::getenv("UKA_TREE_EVICT") != nullptr &&
                                tree_evict_requested();
    if (tree_spec_env || evict_auto_env) {
        const char* tn = std::getenv("UKA_TREE_NODES");
        std::string terr;
        if (!set_tree_spec(tn ? std::atoi(tn) : 8, terr)) {
            if (evict_auto_env) { err = terr; return false; }
            std::fprintf(stderr, "[uka] tree-spec disabled: %s\n", terr.c_str());
        }
    }
    return true;
}

// parity < 0: legacy in-place GDN updates on slot 0 (UKA_NO_PARITY_POOL).
// parity 0/1: Parity State Pool — reads the committed base pool[parity] and
// writes pool[parity ^ 1] (captured pointers differ per parity variant).
void UkaEngine::record_verify_layer_decode_order(int l, int T, hipStream_t ps, int parity) {
    const auto& cfg = model_.config();
    const auto& lw = layers_[l];
    const int H = cfg.embedding_length;
    const int hc = cfg.hc_count;
    const int hc_dim = H * hc;
    const int k = cfg.expert_used_count;
    const int h_v = cfg.ssm_time_step_rank;
    auto copy = [ps](auto* dst, const auto* src, size_t count) {
        hipMemcpyAsync(dst, src, count * sizeof(*src), hipMemcpyDeviceToDevice, ps);
    };
    auto mapped = [&](auto* ptr) {
        const size_t off = reinterpret_cast<uintptr_t>(ptr) - reinterpret_cast<uintptr_t>(v_shared_.host_ptr);
        return reinterpret_cast<decltype(ptr)>(static_cast<uint8_t*>(vs_d0_) + off);
    };

    SessionSlot slot;
    slot.layers.resize(layers_.size());
    slot.ple_history = ple_hist_dev_;
    const size_t state_size = size_t(h_v) * cfg.ssm_state_size * cfg.ssm_state_size;
    const size_t conv_size = size_t(gdn_width_) * (cfg.ssm_conv_kernel - 1);
    if (!lw.is_qsa) {
        auto& state = slot.layers[l];
        state.gdn_state = parity == 0 ? gdn_state_snap_[l] : gdn_state_[l];
        state.gdn_conv = parity == 0 ? gdn_conv_snap_[l] : gdn_conv_state_[l];
        if (parity >= 0) {
            copy(state.gdn_state, parity ? gdn_state_snap_[l] : gdn_state_[l],
                 state_size);
            copy(state.gdn_conv, parity ? gdn_conv_snap_[l] : gdn_conv_state_[l],
                 conv_size);
        }
    }
    const size_t route_base = size_t(l) * kMaxVerifyT * k;
    auto* router_ids = vs_verify_router_ids_ + route_base;
    auto* router_weights = vs_verify_router_weights_ + route_base;
    for (int t = 0; t < T; ++t) {
        const size_t off = size_t(t) * H;
        record_layer_pre(l, ps, false, false, &slot, mapped(vs_posids_) + t,
                         vb_R_ + size_t(t) * hc_dim, vb_ple_emb_ + off, nullptr, true);
        if (lw.has_ple) copy(v_ple_norm_ + size_t(t) * hc_dim, d_ple_norm_, hc_dim);
        if (!lw.is_qsa) {
            copy(v_gdn_qkv_[l] + size_t(t) * gdn_width_, d_qkv_, gdn_width_);
            copy(v_gdn_h_[l] + size_t(t) * gdn_width_, d_h_, gdn_width_);
            copy(v_gdn_gate_[l] + size_t(t) * h_v, d_gdn_gate_, h_v);
            copy(v_gdn_beta_[l] + size_t(t) * h_v, d_beta_, h_v);
        }
        record_layer_shared(l, ps);
        copy(vb_sh_out_ + off, d_sh_out_, H);
        copy(vb_inj_ + size_t(t) * hc, d_inject_, hc);
        copy(vb_xq8_1_ + off / 32, d_x_q8_1_, H / 32);
        if (lw.exp_gate_type != TensorType::Q4_K || lw.exp_up_type != TensorType::Q4_K) {
            copy(vb_xfp16_ + off, d_x_fp16_, H);
        }
        hipMemcpyAsync(router_ids + size_t(t) * k, d_router_ids_, size_t(k) * sizeof(int32_t),
                       hipMemcpyDeviceToHost, ps);
        hipMemcpyAsync(router_weights + size_t(t) * k, d_router_w_, size_t(k) * sizeof(float),
                       hipMemcpyDeviceToHost, ps);
    }
    auto* hot_out = reinterpret_cast<__half*>(vb_hot_out_);
    kernels::launch_fused_experts_r9700_device(
        lw.exp_gate_type, lw.exp_up_type, lw.exp_down_type,
        lw.hot_gate_vram, lw.hot_up_vram, lw.hot_down_vram,
        lw.exp_gate_stride, lw.exp_up_stride, lw.exp_down_stride,
        nullptr, mapped(router_ids), mapped(router_weights),
        vb_xq8_1_, vb_xfp16_, vb_hot_inter_, hot_out,
        H, cfg.expert_ffn_length, k, ps, T, cfg.expert_count);
    kernels::launch_moe_combine_and_gr_write_batch(
        vb_sh_out_, hot_out, nullptr, nullptr, vb_inj_, vb_R_, T, H, hc, ps);
    if (dflash2_.is_loaded() || (dfly2_ckpt_.loaded && dfly2_ckpt_.cfg.has_tap_fusion)) {
        const int tap = dflash2_.tap_slot_for_layer(l);
        if (tap >= 0) {
            kernels::launch_dflash2_stream_mean(vb_R_, v_dflash_cap_, T, H, tap, spec_tap_count(), ps);
        }
    }
}

void UkaEngine::record_verify_layer_pre(int l, int T, hipStream_t ps, int parity) {
    if (use_gguf_decode_order()) {
        record_verify_layer_decode_order(l, T, ps, parity);
        return;
    }
    const auto& cfg = model_.config();
    const auto& lw  = layers_[l];
    const int H      = static_cast<int>(cfg.embedding_length);
    const int hc     = static_cast<int>(cfg.hc_count);
    const int hc_dim = H * hc;
    const int hc_lr  = static_cast<int>(cfg.hc_low_rank);
    const int k_used = static_cast<int>(cfg.expert_used_count);
    const int n_exp  = static_cast<int>(cfg.expert_count);
    const float eps  = cfg.rms_eps;
    auto to_d0 = [&](auto* hp) {
        auto off = reinterpret_cast<uintptr_t>(hp) - reinterpret_cast<uintptr_t>(v_shared_.host_ptr);
        return reinterpret_cast<decltype(hp)>(static_cast<uint8_t*>(vs_d0_) + off);
    };

    if (lw.has_ple) {
        kernels::launch_gemm(lw.ple_key.type,   lw.ple_key.ptr,   vb_ple_emb_, vb_ple_key_, T, hc_dim, H, ps);
        kernels::launch_gemm(lw.ple_value.type, lw.ple_value.ptr, vb_ple_emb_, vb_ple_val_, T, H,      H, ps);
        kernels::launch_ple_postops_batch(
            vb_R_, vb_ple_key_, vb_ple_qry_, vb_ple_val_, vb_ple_g_, vb_ple_gated_, vb_ple_norm_, ple_hist_dev_,
            static_cast<const float*>(lw.ple_norm_key.ptr),
            static_cast<const float*>(lw.ple_norm_query.ptr),
            static_cast<const float*>(lw.ple_norm_conv.ptr),
            static_cast<const float*>(lw.ple_conv1d.ptr),
            T, H, hc, eps, ps);
        hipMemcpyAsync(v_ple_norm_, vb_ple_norm_, size_t(T) * hc_dim * sizeof(float), hipMemcpyDeviceToDevice, ps);
    }

    const bool fused_t = (T == 2 || T == 3 || T == 4 || T == 6 || T == 8);
    kernels::launch_rms_norm_grouped(vb_R_, static_cast<const float*>(lw.hc_attn_norm.ptr), vb_xn_, H, T * hc, hc, eps, ps);
    if (fused_t && lw.hc_attn_down.type == TensorType::UKA_Q8 && lw.hc_attn_up.type == TensorType::UKA_Q8 &&
        lw.hc_attn_inject.type == TensorType::F32) {
        kernels::launch_hc_down_silu_inject_uka_q8_tN(lw.hc_attn_down.ptr,
                                                      static_cast<const float*>(lw.hc_attn_inject.ptr),
                                                      vb_xn_, vb_lo_, vb_inj_, T, hc_lr, hc_dim, hc, ps);
        kernels::launch_hc_up_pre_gated_uka_q8_tN(lw.hc_attn_up.ptr, vb_lo_, vb_xn_, vb_mixed_, T, H, hc, hc_lr, ps);
    } else {
        kernels::launch_gemm(lw.hc_attn_down.type,   lw.hc_attn_down.ptr,   vb_xn_, vb_lo_,      T, hc_lr,  hc_dim, ps);
        kernels::launch_gr_down_silu_batch(vb_lo_, T, hc_lr, hc, ps);
        kernels::launch_gemm(lw.hc_attn_up.type,     lw.hc_attn_up.ptr,     vb_lo_, vb_gate_hc_, T, hc_dim, hc_lr,  ps);
        kernels::launch_gr_pre_gated_batch(vb_xn_, vb_gate_hc_, vb_mixed_, T, H, hc, ps);
        kernels::launch_gemm(lw.hc_attn_inject.type, lw.hc_attn_inject.ptr, vb_xn_, vb_inj_,     T, hc,     hc_dim, ps);
    }

    if (lw.is_qsa) {
        const int n_head = static_cast<int>(cfg.head_count);
        const int n_kv   = static_cast<int>(cfg.head_count_kv);
        const int hd     = static_cast<int>(cfg.key_length);
        if (fused_t && lw.attn_q.type == TensorType::UKA_Q8 && lw.attn_k.type == TensorType::UKA_Q8 && lw.attn_v.type == TensorType::UKA_Q8) {
            kernels::launch_gemm_uka_q8_triple_tN(lw.attn_q.ptr, vb_qfull_, n_head * 2 * hd,
                                                  lw.attn_k.ptr, vb_kraw_,  n_kv * hd,
                                                  lw.attn_v.ptr, vb_vraw_,  n_kv * hd, vb_mixed_, T, H, ps);
        } else {
            kernels::launch_gemm(lw.attn_k.type, lw.attn_k.ptr, vb_mixed_, vb_kraw_,  T, n_kv * hd,       H, ps);
            kernels::launch_gemm(lw.attn_v.type, lw.attn_v.ptr, vb_mixed_, vb_vraw_,  T, n_kv * hd,       H, ps);
            kernels::launch_gemm(lw.attn_q.type, lw.attn_q.ptr, vb_mixed_, vb_qfull_, T, n_head * 2 * hd, H, ps);
        }
        if (kv_int8_) {
            kernels::launch_qsa_k_norm_rope_append_batch_devpos_q8(vb_kraw_, vb_vraw_, static_cast<const float*>(lw.attn_k_norm.ptr),
                                                                   k_cache_q8_[l], k_scale_q8_[l], v_cache_q8_[l], v_scale_q8_[l],
                                                                   T, n_kv, hd, static_cast<int>(cfg.rope_dim),
                                                                   to_d0(vs_pos0_), max_seq_, cfg.rope_freq_base, eps, ps);
            kernels::launch_qsa_q_norm_rope_batch_devpos(vb_qfull_, static_cast<const float*>(lw.attn_q_norm.ptr), vb_qfp16_,
                                                         T, n_head, hd, static_cast<int>(cfg.rope_dim), to_d0(vs_pos0_), cfg.rope_freq_base, eps, ps);
            kernels::launch_qsa_verify_attn_gated_splitk_devpos_q8(vb_qfp16_, vb_qfull_,
                                                                   k_cache_q8_[l], k_scale_q8_[l], v_cache_q8_[l], v_scale_q8_[l],
                                                                   vb_qsa_part_o_, vb_qsa_part_m_, vb_qsa_part_l_, vb_attn_,
                                                                   T, n_head, n_kv, hd, to_d0(vs_pos0_), max_seq_, 1.0f / std::sqrt(float(hd)), ps);
        } else {
            kernels::launch_qsa_k_norm_rope_append_batch_devpos(vb_kraw_, vb_vraw_, static_cast<const float*>(lw.attn_k_norm.ptr),
                                                                k_cache_[l], v_cache_[l], T, n_kv, hd, static_cast<int>(cfg.rope_dim),
                                                                to_d0(vs_pos0_), max_seq_, cfg.rope_freq_base, eps, ps);
            kernels::launch_qsa_q_norm_rope_batch_devpos(vb_qfull_, static_cast<const float*>(lw.attn_q_norm.ptr), vb_qfp16_,
                                                         T, n_head, hd, static_cast<int>(cfg.rope_dim), to_d0(vs_pos0_), cfg.rope_freq_base, eps, ps);
            kernels::launch_qsa_verify_attn_gated_splitk_devpos(vb_qfp16_, vb_qfull_, k_cache_[l], v_cache_[l],
                                                                vb_qsa_part_o_, vb_qsa_part_m_, vb_qsa_part_l_, vb_attn_,
                                                                T, n_head, n_kv, hd, to_d0(vs_pos0_), max_seq_, 1.0f / std::sqrt(float(hd)), ps);
        }
        kernels::launch_gemm(lw.attn_output.type, lw.attn_output.ptr, vb_attn_, vb_bout_, T, H, n_head * hd, ps);
    } else {
        const int S   = static_cast<int>(cfg.ssm_state_size);
        const int h_k = static_cast<int>(cfg.ssm_group_count);
        const int h_v = static_cast<int>(cfg.ssm_time_step_rank);
        const int V   = static_cast<int>(cfg.ssm_inner_size);
        // parity >= 0: verify reads the committed base slot and writes the other
        // pool slot; parity < 0: legacy in-place updates on slot 0.
        const bool pp = parity >= 0;
        const float* st_in  = pp ? (parity ? gdn_state_snap_[l] : gdn_state_[l]) : gdn_state_[l];
        float*       st_out = pp ? (parity ? gdn_state_[l] : gdn_state_snap_[l]) : gdn_state_[l];
        const float* cv_in  = pp ? (parity ? gdn_conv_snap_[l] : gdn_conv_state_[l]) : gdn_conv_state_[l];
        float*       cv_out = pp ? (parity ? gdn_conv_state_[l] : gdn_conv_snap_[l]) : gdn_conv_state_[l];
        if (fused_t && lw.attn_qkv.type == TensorType::UKA_Q8 && lw.attn_gate.type == TensorType::UKA_Q8) {
            kernels::launch_gemm_uka_q8_pair_tN(lw.attn_qkv.ptr, vb_qkv_, gdn_width_,
                                                lw.attn_gate.ptr, vb_z_, V, vb_mixed_, T, H, ps);
        } else {
            kernels::launch_gemm(lw.attn_qkv.type,  lw.attn_qkv.ptr,  vb_mixed_, vb_qkv_,   T, gdn_width_, H, ps);
            kernels::launch_gemm(lw.attn_gate.type, lw.attn_gate.ptr, vb_mixed_, vb_z_,     T, V,     H, ps);
        }
        const int qk = S * h_k;
        if (gdn_vfuse_ && S == 128 && (h_v % h_k) == 0 && vb_gdn_ctr_) {
            // Fused: 2 tiny GEMMs + prep (conv+silu+L2+ab+snapshots) + step_norm
            // replace 6 kernels + 4 D2D snapshot copies with 3 launches.
            kernels::launch_gemm(lw.ssm_alpha.type, lw.ssm_alpha.ptr, vb_mixed_, vb_alpha_, T, h_v, H, ps);
            kernels::launch_gemm(lw.ssm_beta.type,  lw.ssm_beta.ptr,  vb_mixed_, vb_beta_,  T, h_v, H, ps);
            kernels::launch_gdn_verify_prep(cv_in, cv_out, vb_qkv_, static_cast<const float*>(lw.ssm_conv1d.ptr),
                                            v_gdn_qkv_[l], v_gdn_h_[l], nullptr,
                                            vb_alpha_, vb_beta_, nullptr, nullptr, nullptr, 0,
                                            static_cast<const float*>(lw.ssm_dt_bias.ptr),
                                            static_cast<const float*>(lw.ssm_a.ptr),
                                            v_gdn_gate_[l], v_gdn_beta_[l], vb_gdn_ctr_,
                                            T, gdn_width_, h_k, h_v, eps, false, ps);
            kernels::launch_gdn_verify_step_norm(st_in, st_out,
                                                 v_gdn_h_[l], v_gdn_h_[l] + qk, v_gdn_h_[l] + 2 * qk,
                                                 gdn_width_, h_k,
                                                 v_gdn_gate_[l], v_gdn_beta_[l], vb_z_,
                                                 static_cast<const float*>(lw.ssm_norm.ptr), vb_y_,
                                                 vb_gdn_ctr_, T, h_v, S, eps, ps);
        } else {
            hipMemcpyAsync(v_gdn_qkv_[l], vb_qkv_, size_t(T) * gdn_width_ * sizeof(float), hipMemcpyDeviceToDevice, ps);
            kernels::launch_gdn_chunk_conv_silu_l2(cv_in, cv_out, vb_qkv_, static_cast<const float*>(lw.ssm_conv1d.ptr),
                                                   vb_h_, T, gdn_width_, h_k, S, eps, ps);
            hipMemcpyAsync(v_gdn_h_[l], vb_h_, size_t(T) * gdn_width_ * sizeof(float), hipMemcpyDeviceToDevice, ps);
            kernels::launch_gemm(lw.ssm_alpha.type, lw.ssm_alpha.ptr, vb_mixed_, vb_alpha_, T, h_v,   H, ps);
            kernels::launch_gemm(lw.ssm_beta.type,  lw.ssm_beta.ptr,  vb_mixed_, vb_beta_,  T, h_v,   H, ps);
            kernels::launch_gdn_chunk_alpha_beta_gate(vb_alpha_, static_cast<const float*>(lw.ssm_dt_bias.ptr),
                                                      static_cast<const float*>(lw.ssm_a.ptr), vb_beta_, vb_ggate_, T, h_v, ps);
            hipMemcpyAsync(v_gdn_gate_[l], vb_ggate_, size_t(T) * h_v * sizeof(float), hipMemcpyDeviceToDevice, ps);
            hipMemcpyAsync(v_gdn_beta_[l], vb_beta_,  size_t(T) * h_v * sizeof(float), hipMemcpyDeviceToDevice, ps);
            kernels::launch_gdn_chunk_step_out_norm(st_in, st_out, vb_h_, vb_ggate_, vb_beta_, vb_z_,
                                                    static_cast<const float*>(lw.ssm_norm.ptr), vb_y_,
                                                    T, gdn_width_, h_k, h_v, S, eps, ps);
        }
        kernels::launch_gemm(lw.ssm_out.type,   lw.ssm_out.ptr,   vb_y_, vb_bout_,      T, H,     V, ps);
    }
    kernels::launch_gr_write_batch(vb_R_, vb_bout_, vb_inj_, T, H, hc, ps);

    kernels::launch_rms_norm_grouped(vb_R_, static_cast<const float*>(lw.hc_ffn_norm.ptr), vb_xn_, H, T * hc, hc, eps, ps);
    if (fused_t && lw.hc_ffn_down.type == TensorType::UKA_Q8 && lw.hc_ffn_up.type == TensorType::UKA_Q8 &&
        lw.hc_ffn_inject.type == TensorType::F32) {
        kernels::launch_hc_down_silu_inject_uka_q8_tN(lw.hc_ffn_down.ptr,
                                                      static_cast<const float*>(lw.hc_ffn_inject.ptr),
                                                      vb_xn_, vb_lo_, vb_inj_, T, hc_lr, hc_dim, hc, ps);
        kernels::launch_hc_up_pre_gated_uka_q8_tN(lw.hc_ffn_up.ptr, vb_lo_, vb_xn_, vb_mixed_, T, H, hc, hc_lr, ps);
    } else {
        kernels::launch_gemm(lw.hc_ffn_down.type, lw.hc_ffn_down.ptr, vb_xn_, vb_lo_,      T, hc_lr,  hc_dim, ps);
        kernels::launch_gr_down_silu_batch(vb_lo_, T, hc_lr, hc, ps);
        kernels::launch_gemm(lw.hc_ffn_up.type,   lw.hc_ffn_up.ptr,   vb_lo_, vb_gate_hc_, T, hc_dim, hc_lr,  ps);
        kernels::launch_gr_pre_gated_batch(vb_xn_, vb_gate_hc_, vb_mixed_, T, H, hc, ps);
        kernels::launch_gemm(lw.hc_ffn_inject.type, lw.hc_ffn_inject.ptr, vb_xn_, vb_inj_, T, hc, hc_dim, ps);
    }

    kernels::launch_gemm(lw.ffn_gate_inp.type, lw.ffn_gate_inp.ptr, vb_mixed_, vb_rlogits_, T, n_exp, H, ps);
    kernels::launch_router_top10_batch(vb_rlogits_, to_d0(vs_rids_), to_d0(vs_rw_), T, n_exp, k_used, ps);
    kernels::launch_quantize_q8_1(vb_mixed_, vb_xq8_1_, T * H, ps);
    hipMemcpyAsync(vs_x_q8_1_, vb_xq8_1_, size_t(T) * (H / 32) * sizeof(BlockQ8_1), hipMemcpyDeviceToHost, ps);
    if (lw.exp_gate_type != TensorType::Q4_K || lw.exp_up_type != TensorType::Q4_K) {
        kernels::launch_f32_to_fp16_batch(vb_mixed_, vb_xfp16_, T * H, ps);
        hipMemcpyAsync(vs_x_fp16_, vb_xfp16_, size_t(T) * H * sizeof(__half), hipMemcpyDeviceToHost, ps);
    }
}

void UkaEngine::record_verify_layer_shared(int l, int T, hipStream_t ps) {
    const auto& cfg = model_.config();
    const auto& lw  = layers_[l];
    const int H      = static_cast<int>(cfg.embedding_length);
    const int FFN    = static_cast<int>(cfg.expert_ffn_length);

    const bool fused_t = (T == 2 || T == 3 || T == 4 || T == 6 || T == 8);
    if (fused_t && lw.ffn_gate_shexp.type == TensorType::UKA_Q8 && lw.ffn_up_shexp.type == TensorType::UKA_Q8) {
        kernels::launch_shared_gate_up_swiglu_uka_q8_tN(lw.ffn_gate_shexp.ptr, lw.ffn_up_shexp.ptr,
                                                        vb_mixed_, vb_sh_g_, T, FFN, H, ps);
    } else {
        kernels::launch_gemm(lw.ffn_gate_shexp.type, lw.ffn_gate_shexp.ptr, vb_mixed_, vb_sh_g_, T, FFN, H, ps);
        kernels::launch_gemm(lw.ffn_up_shexp.type,   lw.ffn_up_shexp.ptr,   vb_mixed_, vb_sh_u_, T, FFN, H, ps);
        kernels::launch_swiglu(vb_sh_g_, vb_sh_u_, vb_sh_g_, T * FFN, ps);
    }
    kernels::launch_gemm(lw.ffn_down_shexp.type, lw.ffn_down_shexp.ptr, vb_sh_g_, vb_sh_out_, T, H, FFN, ps);
    kernels::launch_shared_gate_scale_batch(vb_mixed_, static_cast<const float*>(lw.ffn_gate_inp_shexp.ptr), vb_sh_out_, T, H, ps);
}

void UkaEngine::record_verify_lm(int T, hipStream_t ps) {
    const auto& cfg = model_.config();
    const int H      = static_cast<int>(cfg.embedding_length);
    const int hc     = static_cast<int>(cfg.hc_count);
    const int hc_dim = H * hc;
    const int hc_lr  = static_cast<int>(cfg.hc_low_rank);
    const float eps  = cfg.rms_eps;
    auto to_d0 = [&](auto* hp) {
        auto off = reinterpret_cast<uintptr_t>(hp) - reinterpret_cast<uintptr_t>(v_shared_.host_ptr);
        return reinterpret_cast<decltype(hp)>(static_cast<uint8_t*>(vs_d0_) + off);
    };

    const bool fused_t = (T == 2 || T == 3 || T == 4 || T == 6 || T == 8);
    hipMemcpyAsync(v_R_out_, vb_R_, size_t(T) * hc_dim * sizeof(float), hipMemcpyDeviceToDevice, ps);
    if (use_gguf_decode_order()) {
        verify_lm_record_fused_ = lmhead_verify_fused();
        const int vocab = static_cast<int>(tok_.vocab_size());
        for (int t = 0; t < T; ++t) {
            record_final_hc(ps, vb_R_ + size_t(t) * hc_dim);
            if (verify_lm_record_fused_) {
                kernels::launch_lmhead_argmax(w_output_.type, w_output_.ptr, d_mixed_, 1, vocab, H,
                    d_ban_mask_, ban_penalty_, nullptr, 1.0f, to_d0(vs_preds_) + t, ps);
            } else {
                project(w_output_, d_mixed_, v_logits_ + size_t(t) * vocab, vocab, H, ps);
            }
        }
        if (!verify_lm_record_fused_) {
            kernels::launch_argmax_f32_batch(v_logits_, T, vocab, to_d0(vs_preds_), ps, d_ban_mask_, ban_penalty_);
        }
        return;
    }

    kernels::launch_rms_norm_grouped(vb_R_, static_cast<const float*>(w_out_hc_norm_.ptr), vb_xn_, H, T * hc, hc, eps, ps);
    if (fused_t && w_out_hc_down_.type == TensorType::UKA_Q8 && w_out_hc_up_.type == TensorType::UKA_Q8) {
        kernels::launch_hc_down_silu_inject_uka_q8_tN(w_out_hc_down_.ptr, nullptr, vb_xn_, vb_lo_, nullptr, T, hc_lr, hc_dim, hc, ps);
        kernels::launch_hc_up_pre_gated_uka_q8_tN(w_out_hc_up_.ptr, vb_lo_, vb_xn_, vb_mixed_, T, H, hc, hc_lr, ps);
    } else {
        kernels::launch_gemm(w_out_hc_down_.type, w_out_hc_down_.ptr, vb_xn_, vb_lo_,      T, hc_lr,  hc_dim, ps);
        kernels::launch_gr_down_silu_batch(vb_lo_, T, hc_lr, hc, ps);
        kernels::launch_gemm(w_out_hc_up_.type,   w_out_hc_up_.ptr,   vb_lo_, vb_gate_hc_, T, hc_dim, hc_lr,  ps);
        kernels::launch_gr_pre_gated_batch(vb_xn_, vb_gate_hc_, vb_mixed_, T, H, hc, ps);
    }
    if (lmhead_verify_fused() &&
        kernels::launch_lmhead_argmax(w_output_.type, w_output_.ptr, vb_mixed_, T,
                                      static_cast<int>(tok_.vocab_size()), H,
                                      d_ban_mask_, ban_penalty_,
                                      (sampling_.repeat_penalty > 1.0f) ? d_tok_hist_ : nullptr,
                                      sampling_.repeat_penalty,
                                      to_d0(vs_preds_), ps)) {
        verify_lm_record_fused_ = true;
        return;
    }
    kernels::launch_gemm(w_output_.type, w_output_.ptr, vb_mixed_, v_logits_, T, static_cast<int>(tok_.vocab_size()), H, ps);
    kernels::launch_argmax_f32_batch(v_logits_, T, static_cast<int>(tok_.vocab_size()), to_d0(vs_preds_), ps, d_ban_mask_, ban_penalty_);
    verify_lm_record_fused_ = false;
}

void UkaEngine::build_verify_graphs(int T) {
    // EXL3 verify uses direct kernel launches (the dual-GPU MoE exchange needs
    // host gathers + stream syncs that cannot be captured into HIP Graphs).
    if (exl3_ || T <= 0 || T > kMaxVerifyT || std::getenv("UKA_NO_GRAPH") != nullptr) return;
    auto& gs = v_graphs_[T];
    if (gs.ready) return;
    hipSetDevice(rt_.primary().id);
    hipStream_t ps = rt_.primary_stream();
    const int n_layers = static_cast<int>(layers_.size());
    // With the Parity State Pool on, each step alternates the base/scratch pool
    // slots, so capture both pointer variants; otherwise a single in-place
    // variant indexed by parity 0.
    const int n_par = parity_pool_ ? 2 : 1;
    const bool decode_order = use_gguf_decode_order();
    const int pre_graph_count = decode_order ? 1 : n_layers;
    for (int p = 0; p < n_par; ++p) {
        gs.pre[p].assign(pre_graph_count, nullptr);
        if (!decode_order) gs.sh[p].assign(n_layers, nullptr);
    }
    auto fail_cleanup = [&]() {
        for (int p = 0; p < 2; ++p) {
            for (auto g : gs.pre[p]) if (g) hipGraphExecDestroy(g);
            gs.pre[p].clear();
            for (auto g : gs.sh[p]) if (g) hipGraphExecDestroy(g);
            gs.sh[p].clear();
        }
        if (gs.lm) { hipGraphExecDestroy(gs.lm); gs.lm = nullptr; }
        gs.ready = false;
    };
    for (int p = 0; p < n_par; ++p) {
        const int cap_par = parity_pool_ ? p : -1;
        for (int l = 0; l < pre_graph_count; ++l) {
            hipGraph_t g = nullptr;
            if (hipStreamBeginCapture(ps, hipStreamCaptureModeRelaxed) != hipSuccess) { fail_cleanup(); return; }
            if (decode_order) {
                for (int layer = 0; layer < n_layers; ++layer) {
                    record_verify_layer_decode_order(layer, T, ps, cap_par);
                }
            } else {
                record_verify_layer_pre(l, T, ps, cap_par);
            }
            if (hipStreamEndCapture(ps, &g) != hipSuccess || !g) { fail_cleanup(); return; }
            if (hipGraphInstantiate(&gs.pre[p][l], g, nullptr, nullptr, 0) != hipSuccess) {
                hipGraphDestroy(g); fail_cleanup(); return;
            }
            upload_graph_exec(gs.pre[p][l], ps);
            hipGraphDestroy(g);

            if (decode_order) continue;
            hipGraph_t sg = nullptr;
            if (hipStreamBeginCapture(ps, hipStreamCaptureModeRelaxed) != hipSuccess) { fail_cleanup(); return; }
            record_verify_layer_shared(l, T, ps);
            if (hipStreamEndCapture(ps, &sg) != hipSuccess || !sg) { fail_cleanup(); return; }
            if (hipGraphInstantiate(&gs.sh[p][l], sg, nullptr, nullptr, 0) != hipSuccess) {
                hipGraphDestroy(sg); fail_cleanup(); return;
            }
            upload_graph_exec(gs.sh[p][l], ps);
            hipGraphDestroy(sg);
        }
    }
    hipGraph_t lg = nullptr;
    if (hipStreamBeginCapture(ps, hipStreamCaptureModeRelaxed) != hipSuccess) { fail_cleanup(); return; }
    record_verify_lm(T, ps);
    if (hipStreamEndCapture(ps, &lg) != hipSuccess || !lg) { fail_cleanup(); return; }
    if (hipGraphInstantiate(&gs.lm, lg, nullptr, nullptr, 0) != hipSuccess) {
        hipGraphDestroy(lg); fail_cleanup(); return;
    }
    upload_graph_exec(gs.lm, ps);
    hipGraphDestroy(lg);
    gs.lm_fused = verify_lm_record_fused_;
    gs.ready = true;
}

bool UkaEngine::verify_tokens_batch(const std::vector<int32_t>& toks, std::vector<int32_t>& out_preds, std::string& err) {
    const int T = static_cast<int>(toks.size());
    if (T <= 0 || T > kMaxVerifyT || !verify_ready_) {
        err = "Invalid verify batch size";
        return false;
    }
    if (exl3_) return verify_tokens_batch_exl3(toks, out_preds, err);

    const auto& cfg = model_.config();
    const int H        = static_cast<int>(cfg.embedding_length);
    const int FFN      = static_cast<int>(cfg.expert_ffn_length);
    const int hc       = static_cast<int>(cfg.hc_count);
    const int hc_dim   = H * hc;
    const int k_used   = static_cast<int>(cfg.expert_used_count);
    const int n_exp    = static_cast<int>(cfg.expert_count);
    const int n_layers = static_cast<int>(cfg.block_count);
    const bool decode_order = use_gguf_decode_order();
    const bool use_vg = v_graphs_[T].ready &&
        (v_graphs_[T].sh[0].empty() == decode_order);
    const int vpar     = parity_pool_ ? gdn_parity_ : 0;

    hipSetDevice(rt_.primary().id);
    hipStream_t ps = rt_.primary_stream();
    hipStream_t hs = rt_.helper_stream();
    // Order behind any in-flight async partial-accept replay: it reads the slot
    // this verify now writes (new scratch = old base) and produces the new base.
    gdn_commit_wait(ps);

    // Batched verification writes KV without maintaining pooled index keys.
    decode_index_valid_ = false;
    *vs_pos0_ = cur_pos_;
    if (decode_order) {
        for (int t = 0; t < T; ++t) vs_posids_[t] = cur_pos_ + t;
    }

    // Snapshot GDN + PLE recurrent states before mutating (D2D at 640 GB/s = ~0.18 ms!)
    // With the Parity State Pool on, verify reads the immutable base slot and
    // writes the other slot — no per-step GDN snapshots at all (108 MiB saved).
    if (!parity_pool_) {
        for (int l = 0; l < n_layers; ++l) {
            if (!layers_[l].is_qsa) {
                hipMemcpyAsync(gdn_state_snap_[l], gdn_state_[l],
                               size_t(cfg.ssm_state_size) * cfg.ssm_time_step_rank * cfg.ssm_state_size * sizeof(float),
                               hipMemcpyDeviceToDevice, ps);
                hipMemcpyAsync(gdn_conv_snap_[l], gdn_conv_state_[l],
                               size_t(gdn_width_) * (cfg.ssm_conv_kernel - 1) * sizeof(float),
                               hipMemcpyDeviceToDevice, ps);
            }
        }
    }
    hipMemcpyAsync(ple_hist_snap_, ple_hist_dev_, size_t(hc_dim) * 9 * sizeof(float), hipMemcpyDeviceToDevice, ps);

    auto to_d0 = [&](auto* hp) {
        auto off = reinterpret_cast<uintptr_t>(hp) - reinterpret_cast<uintptr_t>(v_shared_.host_ptr);
        return reinterpret_cast<decltype(hp)>(static_cast<uint8_t*>(vs_d0_) + off);
    };
    auto to_d1 = [&](auto* hp) {
        auto off = reinterpret_cast<uintptr_t>(hp) - reinterpret_cast<uintptr_t>(v_shared_.host_ptr);
        return reinterpret_cast<decltype(hp)>(static_cast<uint8_t*>(vs_d1_) + off);
    };

    for (int t = 0; t < T; ++t) compute_ple_host(toks[t], vs_ple_host_ + size_t(t) * H);
    hipMemcpyAsync(vb_ple_emb_, vs_ple_host_, size_t(T) * H * sizeof(float), hipMemcpyHostToDevice, ps);
    hipMemcpyAsync(vb_toks_, toks.data(), size_t(T) * sizeof(int32_t), hipMemcpyHostToDevice, ps);
    if (w_token_embd_.type == TensorType::Q5_K) {
        kernels::launch_embed_q5_k_to_hc_batch(w_token_embd_.ptr, vb_toks_, vb_R_, T, H, hc, ps);
    } else {
        kernels::launch_embed_q8_0_to_hc_batch(w_token_embd_.ptr, vb_toks_, vb_R_, T, H, hc, ps);
    }

    // Zero-alloc O(T * k_used) flat linked-list bucketer (no heap allocs, no 512-loop clear!)
    int32_t b_head[512];
    int32_t b_active[160];
    int32_t b_next[160];
    int32_t b_tok[160];
    float   b_wt[160];
    std::memset(b_head, -1, sizeof(b_head));

    auto spin_wait = [](hipStream_t st, hipEvent_t ev) {
        if (const auto status = hipEventRecord(ev, st); status != hipSuccess) return status;
        hipError_t status;
        while ((status = hipEventQuery(ev)) == hipErrorNotReady) _mm_pause();
        return status;
    };

    auto capture_tap = [&](int l) {
        if (dflash2_.is_loaded() ||
            (dfly2_ckpt_.loaded && dfly2_ckpt_.cfg.has_tap_fusion)) {
            const int dslot = dflash2_.tap_slot_for_layer(l);
            if (dslot >= 0) {
                kernels::launch_dflash2_stream_mean(vb_R_, v_dflash_cap_, T, H, dslot, spec_tap_count(), ps);
            }
        }
    };
    if (decode_order && use_vg &&
        !exl3_status(hipGraphLaunch(v_graphs_[T].pre[vpar][0], ps), err)) return false;
    for (int l = 0; l < n_layers && !(decode_order && use_vg); ++l) {
        if (decode_order) {
            record_verify_layer_decode_order(l, T, ps, parity_pool_ ? gdn_parity_ : -1);
            continue;
        }
        const auto& lw = layers_[l];
        if (use_vg) {
            hipGraphLaunch(v_graphs_[T].pre[vpar][l], ps);
        } else {
            record_verify_layer_pre(l, T, ps, parity_pool_ ? gdn_parity_ : -1);
        }
        if (!exl3_status(spin_wait(ps, ev_primary_), err)) return false;

        int n_act = 0;
        int n_p = 0;
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j < k_used; ++j) {
                const int eid = vs_rids_[t * k_used + j];
                const float w = vs_rw_[t * k_used + j];
                if (eid >= 0 && eid < n_exp) {
                    ++expert_counts_[size_t(l) * n_exp + eid];
                    if (b_head[eid] < 0) b_active[n_act++] = eid;
                    b_tok[n_p]  = t;
                    b_wt[n_p]   = w;
                    b_next[n_p] = b_head[eid];
                    b_head[eid] = n_p++;
                }
            }
        }

        int n_hot_g = 0, hot_p = 0, n_cold_g = 0, cold_p = 0;
        vs_hot_meta_->hoff[0] = 0;
        vs_coff_[0] = 0;
        for (int ai = 0; ai < n_act; ++ai) {
            const int eid = b_active[ai];
            const int slot = lw.hot_slot[eid];
            if (slot >= 0) {
                vs_hot_meta_->hgate[n_hot_g] = static_cast<const uint8_t*>(lw.hot_gate_vram) + size_t(slot) * lw.exp_gate_stride;
                vs_hot_meta_->hup[n_hot_g]   = static_cast<const uint8_t*>(lw.hot_up_vram)   + size_t(slot) * lw.exp_up_stride;
                vs_hot_meta_->hdown[n_hot_g] = static_cast<const uint8_t*>(lw.hot_down_vram) + size_t(slot) * lw.exp_down_stride;
                for (int idx = b_head[eid]; idx >= 0; idx = b_next[idx]) {
                    vs_hot_meta_->htok[hot_p] = b_tok[idx];
                    vs_hot_meta_->hw[hot_p]   = b_wt[idx];
                    ++hot_p;
                }
                vs_hot_meta_->hoff[++n_hot_g] = hot_p;
            } else {
                vs_cgate_[n_cold_g] = static_cast<const uint8_t*>(lw.cold_gate_base) + size_t(eid) * lw.exp_gate_stride;
                vs_cup_[n_cold_g]   = static_cast<const uint8_t*>(lw.cold_up_base)   + size_t(eid) * lw.exp_up_stride;
                vs_cdown_[n_cold_g] = static_cast<const uint8_t*>(lw.cold_down_base) + size_t(eid) * lw.exp_down_stride;
                for (int idx = b_head[eid]; idx >= 0; idx = b_next[idx]) {
                    vs_ctok_[cold_p] = b_tok[idx];
                    vs_cw_[cold_p]   = b_wt[idx];
                    ++cold_p;
                }
                vs_coff_[++n_cold_g] = cold_p;
            }
            b_head[eid] = -1; // O(n_act) reset!
        }
        if (expert_trace_fp_) {
            std::fprintf(expert_trace_fp_, "verify,%d,%d,%d,%d,%d,%d,%d,", cur_pos_, T, l, hot_p, cold_p, n_hot_g, n_cold_g);
            for (int ai = 0; ai < n_act; ++ai) {
                std::fprintf(expert_trace_fp_, "%s%d", (ai ? ";" : ""), b_active[ai]);
            }
            std::fputc('\n', expert_trace_fp_);
        }

        if (n_cold_g > 0 && rt_.has_helper()) {
            hipSetDevice(rt_.helper().id);
            hipMemsetAsync(vc_out_f32_, 0, size_t(T) * H * sizeof(float), hs);
            kernels::launch_grouped_moe_experts_t4_q8_1(
                lw.exp_gate_type, to_d1(vs_cgate_),
                lw.exp_up_type,   to_d1(vs_cup_),
                lw.exp_down_type, to_d1(vs_cdown_),
                to_d1(vs_coff_), to_d1(vs_ctok_), to_d1(vs_cw_),
                to_d1(vs_x_q8_1_), to_d1(vs_x_fp16_), vc_inter_, vc_out_f32_,
                n_cold_g, H, FFN, hs);
            int8_t* vs_cold_q8 = reinterpret_cast<int8_t*>(vs_cold_fp16_);
            __half* vs_cold_sc = reinterpret_cast<__half*>(vs_cold_q8 + size_t(T) * H);
            kernels::launch_f32_to_q8_32_batch(vc_out_f32_, to_d1(vs_cold_q8), to_d1(vs_cold_sc), T * H, hs);
            const uint32_t sync_seq = ++helper_sync_seq_;
            hipStreamWriteValue32(hs, dev1_ptr(s_sync_flag_), sync_seq, 0);
            hipSetDevice(rt_.primary().id);
        }

        if (use_vg) {
            hipGraphLaunch(v_graphs_[T].sh[vpar][l], ps);
        } else {
            record_verify_layer_shared(l, T, ps);
        }

        if (n_hot_g > 0) {
            hipMemcpyAsync(vb_hot_meta_, vs_hot_meta_, sizeof(VerifyHotMeta), hipMemcpyHostToDevice, ps);
            hipMemsetAsync(vb_hot_out_, 0, size_t(T) * H * sizeof(float), ps);
            kernels::launch_grouped_moe_experts_t4_q8_1(
                lw.exp_gate_type, vb_hot_meta_->hgate,
                lw.exp_up_type,   vb_hot_meta_->hup,
                lw.exp_down_type, vb_hot_meta_->hdown,
                vb_hot_meta_->hoff, vb_hot_meta_->htok, vb_hot_meta_->hw,
                vb_xq8_1_, vb_xfp16_, vb_hot_inter_, vb_hot_out_,
                n_hot_g, H, FFN, ps);
            kernels::launch_add_fp32_to_fp32(vb_sh_out_, vb_hot_out_, T * H, ps);
        }

        if (n_cold_g > 0 && rt_.has_helper()) {
            hipStreamWaitValue32(ps, dev0_ptr(s_sync_flag_), helper_sync_seq_, hipStreamWaitValueGte);
            int8_t* vs_cold_q8 = reinterpret_cast<int8_t*>(vs_cold_fp16_);
            __half* vs_cold_sc = reinterpret_cast<__half*>(vs_cold_q8 + size_t(T) * H);
            kernels::launch_q8_32_add_to_fp32(vb_sh_out_, to_d0(vs_cold_q8), to_d0(vs_cold_sc), T * H, ps);
        }
        kernels::launch_gr_write_batch(vb_R_, vb_sh_out_, vb_inj_, T, H, hc, ps);
        capture_tap(l);
    }

    // The fused lm epilogue consumes d_tok_hist_ inside the (possibly graphed)
    // lm pass — flush staged window updates before it, not after.
    if (use_vg ? v_graphs_[T].lm_fused : lmhead_verify_fused()) hist_flush(ps);
    if (use_vg) {
        hipGraphLaunch(v_graphs_[T].lm, ps);
    } else {
        record_verify_lm(T, ps);
    }
    last_verify_fused_ = use_vg ? v_graphs_[T].lm_fused : verify_lm_record_fused_;
    if (!exl3_status(spin_wait(ps, ev_primary_), err)) return false;

    if (decode_order) {
        for (int l = 0; l < n_layers; ++l) {
            const size_t base = size_t(l) * kMaxVerifyT * k_used;
            for (int i = 0; i < T * k_used; ++i) {
                const int eid = vs_verify_router_ids_[base + i];
                const float weight = vs_verify_router_weights_[base + i];
                if (static_cast<unsigned>(eid) >= cfg.expert_count || !std::isfinite(weight)) {
                    err = "Invalid verify router output at layer " + std::to_string(l);
                    return false;
                }
                ++expert_counts_[size_t(l) * n_exp + eid];
            }
        }
    }

    out_preds.resize(T);
    for (int t = 0; t < T; ++t) out_preds[t] = vs_preds_[t];
    cur_pos_ += T;
    return true;
}

// ============================================================================
// EXL3 Speculative Verify (Trellis WMMA projections + dual-GPU MoE exchange)
// Mirrors verify_tokens_batch semantics exactly: identical greedy argmax,
// identical GDN/PLE snapshot & replay state, identical KV writes, identical
// DFlash2 hidden-state taps. No HIP Graphs (host gathers + stream syncs).
// ============================================================================
// Debug-only: per-layer |R| checksums to bisect tree-vs-linear verify drift.
static void dbg_dump_r(const char* tag, int l, const char* phase, const float* R,
                       int n_rows, int hc_dim, hipStream_t ps) {
    if (!std::getenv("UKA_TREE_DEBUG")) return;
    std::vector<float> h(size_t(n_rows) * hc_dim);
    hipMemcpyAsync(h.data(), R, h.size() * sizeof(float), hipMemcpyDeviceToHost, ps);
    hipStreamSynchronize(ps);
    std::fprintf(stderr, "[dbg-R] %s l=%02d %s |", tag, l, phase);
    for (int r = 0; r < n_rows; ++r) {
        double s = 0;
        for (int c = 0; c < hc_dim; ++c) s += std::fabs(h[size_t(r) * hc_dim + c]);
        std::fprintf(stderr, " %.3f", s);
    }
    std::fprintf(stderr, "\n");
}

bool UkaEngine::verify_tokens_batch_exl3(const std::vector<int32_t>& toks, std::vector<int32_t>& out_preds, std::string& err) {
    // T may shrink below toks.size() at the layer-0 router boundary when
    // HybridSpec prunes tail candidates; every per-row structure below is
    // indexed by row, so only the kept prefix is processed.
    int T = static_cast<int>(toks.size());
    if (expert_aware_)
        for (int t = 0; t < T && t < kMaxVerifyT; ++t) ea_node_sets_[t].clear();
    if (hybridspec_)
        for (int t = 0; t < T && t < kMaxVerifyT; ++t) hs_row_sets_[t].clear();
    const auto& cfg = model_.config();
    const int H        = static_cast<int>(cfg.embedding_length);
    const int FFN      = static_cast<int>(cfg.expert_ffn_length);
    const int hc       = static_cast<int>(cfg.hc_count);
    const int hc_dim   = H * hc;
    const int hc_lr    = static_cast<int>(cfg.hc_low_rank);
    const int k_used   = static_cast<int>(cfg.expert_used_count);
    const int n_exp    = static_cast<int>(cfg.expert_count);
    const int n_layers = static_cast<int>(cfg.block_count);
    const int Sd       = static_cast<int>(cfg.ssm_state_size);
    const int h_k      = static_cast<int>(cfg.ssm_group_count);
    const int h_v      = static_cast<int>(cfg.ssm_time_step_rank);
    const int V        = static_cast<int>(cfg.ssm_inner_size);
    const int qk       = Sd * h_k;
    const int Cexp     = 3 * V;
    const float eps    = cfg.rms_eps;
    const size_t max_pairs = size_t(kMaxVerifyT) * k_used;

    hipSetDevice(rt_.primary().id);
    hipStream_t ps = rt_.primary_stream();
    hipStream_t hs = rt_.helper_stream();
    // Order behind any in-flight async partial-accept replay (see
    // verify_tokens_batch).
    gdn_commit_wait(ps);

    // Reuse the prefill scratch (sized for T<=512 chunks) for fp16 GEMM inputs,
    // expanded GDN rows, and the pinned dual-GPU MoE exchange buffer.
    if (!ensure_prefill_scratch(512, err)) return false;
    PfScratch& S = pf_scr_;
    __half *e_x = S.exl3_x, *e_xr = S.exl3_xr, *e_hh = S.exl3_hh;
    SharedBuffer& pf_shared = S.shared;
    void *pfs_d0 = S.pfs_d0, *pfs_d1 = S.pfs_d1;

    uint8_t* psp = static_cast<uint8_t*>(pf_shared.host_ptr);
    auto ptake = [&](size_t bytes) -> void* {
        void* p = psp;
        psp += (bytes + 63) & ~size_t(63);
        return p;
    };
    auto to_d0 = [&](auto* hp) {
        auto off = reinterpret_cast<uintptr_t>(hp) - reinterpret_cast<uintptr_t>(pf_shared.host_ptr);
        return reinterpret_cast<decltype(hp)>(static_cast<uint8_t*>(pfs_d0) + off);
    };
    auto to_d1 = [&](auto* hp) {
        auto off = reinterpret_cast<uintptr_t>(hp) - reinterpret_cast<uintptr_t>(pf_shared.host_ptr);
        return reinterpret_cast<decltype(hp)>(static_cast<uint8_t*>(pfs_d1) + off);
    };
    auto v_to_d0 = [&](auto* hp) {
        auto off = reinterpret_cast<uintptr_t>(hp) - reinterpret_cast<uintptr_t>(v_shared_.host_ptr);
        return reinterpret_cast<decltype(hp)>(static_cast<uint8_t*>(vs_d0_) + off);
    };
    auto v_to_d1 = [&](auto* hp) {
        auto off = reinterpret_cast<uintptr_t>(hp) - reinterpret_cast<uintptr_t>(v_shared_.host_ptr);
        return reinterpret_cast<decltype(hp)>(static_cast<uint8_t*>(vs_d1_) + off);
    };

    __half*     sh_x_fp16   = static_cast<__half*>(ptake(size_t(kMaxVerifyT) * H * sizeof(__half)));
    Exl3Expert* sh_hot_e    = static_cast<Exl3Expert*>(ptake(max_pairs * sizeof(Exl3Expert)));
    Exl3Expert* sh_cold_e   = static_cast<Exl3Expert*>(ptake(max_pairs * sizeof(Exl3Expert)));
    float*      sh_hot_w    = static_cast<float*>(ptake(max_pairs * sizeof(float)));
    float*      sh_cold_w   = static_cast<float*>(ptake(max_pairs * sizeof(float)));
    // Expert-Union Grouped MoE metadata: group offsets, per-pair token/group,
    // per-group K-split counts and per-token pair maps (router order).
    int32_t*    sh_ghot_off    = static_cast<int32_t*>(ptake((max_pairs + 1) * sizeof(int32_t)));
    int32_t*    sh_gcold_off   = static_cast<int32_t*>(ptake((max_pairs + 1) * sizeof(int32_t)));
    int32_t*    sh_ghot_tok    = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_gcold_tok   = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_ghot_grp    = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_gcold_grp   = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_ghot_sgu    = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_ghot_sdn    = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_gcold_sgu   = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_gcold_sdn   = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_ghot_tpair  = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_gcold_tpair = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    float*      sh_cold_out = static_cast<float*>(ptake(size_t(kMaxVerifyT) * H * sizeof(float)));
    int32_t*    sh_pos      = static_cast<int32_t*>(ptake(size_t(kMaxVerifyT) * sizeof(int32_t)));
    int32_t*    sh_flags    = static_cast<int32_t*>(ptake(size_t(kMaxVerifyT) * sizeof(int32_t)));
    int32_t*    sh_toks     = static_cast<int32_t*>(ptake(size_t(kMaxVerifyT) * sizeof(int32_t)));
    __half*     hot16       = e_hh;
    __half*     cold16      = e_hh + size_t(kMaxVerifyT) * H;

    // Decode-identical math: the fused EXL3 GEMV is row-independent, so run it in
    // m<=8 chunks (the WMMA GEMM at m>=16 diverges numerically and flips argmax).
    auto exl3_mm = [&](const DeviceTensor& w, const __half* x, float* y, int m) -> bool {
        for (int off = 0; off < m; off += 8) {
            const int mm = std::min(8, m - off);
            hipError_t st = launch_exl3_gemv_f16(
                w.matrix, reinterpret_cast<const _Float16*>(x) + size_t(off) * w.matrix.cols,
                y + size_t(off) * w.matrix.rows, reinterpret_cast<_Float16*>(e_xr), mm, ps);
            if (!exl3_status(st, err)) return false;
        }
        return true;
    };
    // Dense weights: launch_gemv_batch reads W once for all T rows with the
    // same per-row accumulation order as launch_gemv (bit-identical output).
    auto dense_mm = [&](const DeviceTensor& w, const float* x, float* y, int N, int K) {
        kernels::launch_gemv_batch(w.type, w.ptr, x, y, N, K, T, ps);
    };
    auto spin_wait = [](hipStream_t st, hipEvent_t ev) {
        hipEventRecord(ev, st);
        while (hipEventQuery(ev) == hipErrorNotReady) _mm_pause();
    };

    // Batched verification writes KV without maintaining pooled index keys.
    decode_index_valid_ = false;
    *vs_pos0_ = cur_pos_;
    for (int t = 0; t < T; ++t) sh_pos[t] = cur_pos_ + t;

    // Snapshot GDN + PLE recurrent states before mutating. With the Parity
    // State Pool on, the base slot stays immutable — no GDN snapshots needed.
    if (!parity_pool_) {
        for (int l = 0; l < n_layers; ++l) {
            if (!layers_[l].is_qsa) {
                hipMemcpyAsync(gdn_state_snap_[l], gdn_state_[l],
                               size_t(cfg.ssm_state_size) * cfg.ssm_time_step_rank * cfg.ssm_state_size * sizeof(float),
                               hipMemcpyDeviceToDevice, ps);
                hipMemcpyAsync(gdn_conv_snap_[l], gdn_conv_state_[l],
                               size_t(gdn_width_) * (cfg.ssm_conv_kernel - 1) * sizeof(float),
                               hipMemcpyDeviceToDevice, ps);
            }
        }
    }
    hipMemcpyAsync(ple_hist_snap_, ple_hist_dev_, size_t(hc_dim) * 9 * sizeof(float), hipMemcpyDeviceToDevice, ps);

    for (int t = 0; t < T; ++t) compute_ple_host(toks[t], vs_ple_host_ + size_t(t) * H);
    hipMemcpyAsync(vb_ple_emb_, vs_ple_host_, size_t(T) * H * sizeof(float), hipMemcpyHostToDevice, ps);
    for (int t = 0; t < T; ++t) sh_toks[t] = toks[t];
    launch_exl3_embed_batch_hc(static_cast<const uint16_t*>(w_token_embd_.ptr),
                               to_d0(sh_toks), vb_R_, T, H, hc, ps);

    // Counts that produce the same gate/up and down split counts can
    // share weights without changing either projection's reduction order.
    const bool moe_grouped = !std::getenv("UKA_EXL3_MOE_PERTOKEN");
    std::vector<int32_t> b_head_vec(size_t(n_exp) * 32, -1);
    int32_t* b_head = b_head_vec.data();
    std::vector<int32_t> b_active(max_pairs), b_next(max_pairs),
        b_tok(max_pairs), b_jdx(max_pairs);
    // Mirrors pick_splits() in exl3_ops.hip (incl. env overrides) so grouped
    // grids/split buffers match the per-token launches exactly.
    auto moe_pick = [](int blocks, int cols, int target, const char* env) {
        int splits = 1;
        if (blocks < target && cols >= 256) {
            splits = (target + blocks - 1) / blocks;
            const int bound = cols / 256;
            if (splits > bound) splits = bound;
            if (splits > 32) splits = 32;
        }
        if (const char* e = std::getenv(env)) splits = std::atoi(e) < 1 ? 1 : std::atoi(e);
        return splits;
    };
    auto moe_splits_gu = [&](int cnt) {
        return moe_pick((FFN / 128) * cnt * 2, 4096, 640, "UKA_PREP_SPLITS");
    };
    auto moe_splits_dn = [&](int cnt) {
        return moe_pick((H / 128) * cnt, 4096, 160, "UKA_DOWN_SPLITS");
    };

    int split_class[16]{}, gu_splits[16]{}, down_splits[16]{};
    for (int c = 1; c <= k_used; ++c) {
        gu_splits[c] = moe_splits_gu(c);
        down_splits[c] = moe_splits_dn(c);
        int rep = 1;
        while (gu_splits[rep] != gu_splits[c] || down_splits[rep] != down_splits[c]) ++rep;
        split_class[c] = rep;
    }

    for (int l = 0; l < n_layers; ++l) {
        const auto& lw = layers_[l];

        // PLE + GDN + QSA use the same per-token kernels as decode — the batched
        // chunked kernels accumulate differently and the residual logits error
        // (~0.1 abs) flips argmax on near-ties. Row-local ops stay batched.
        if (lw.has_ple) {
            dense_mm(lw.ple_key,   vb_ple_emb_, vb_ple_key_, hc_dim, H);
            dense_mm(lw.ple_value, vb_ple_emb_, vb_ple_val_, H,      H);
            kernels::launch_rms_norm_grouped(vb_ple_key_, static_cast<const float*>(lw.ple_norm_key.ptr),
                                             vb_ple_key_, H, T * hc, hc, eps, ps);
            for (int t = 0; t < T; ++t) {
                kernels::launch_ple_token_step(vb_R_ + size_t(t) * hc_dim, vb_ple_key_ + size_t(t) * hc_dim,
                                               vb_ple_val_ + size_t(t) * H,
                                               static_cast<const float*>(lw.ple_norm_query.ptr),
                                               static_cast<const float*>(lw.ple_norm_conv.ptr),
                                               static_cast<const float*>(lw.ple_conv1d.ptr),
                                               ple_hist_dev_, vb_ple_gated_ + size_t(t) * hc_dim,
                                               vb_ple_norm_ + size_t(t) * hc_dim,
                                               1, H, hc, eps, ps);
            }
            hipMemcpyAsync(v_ple_norm_, vb_ple_norm_, size_t(T) * hc_dim * sizeof(float), hipMemcpyDeviceToDevice, ps);
        }

        // Half 1: HC read -> GDN or QSA -> HC write
        kernels::launch_rms_norm_grouped(vb_R_, static_cast<const float*>(lw.hc_attn_norm.ptr), vb_xn_, H, T * hc, hc, eps, ps);
        dense_mm(lw.hc_attn_down,   vb_xn_, vb_lo_,      hc_lr,  hc_dim);
        kernels::launch_gr_down_silu_batch(vb_lo_, T, hc_lr, hc, ps);
        dense_mm(lw.hc_attn_up,     vb_lo_, vb_gate_hc_, hc_dim, hc_lr);
        kernels::launch_gr_pre_gated_batch(vb_xn_, vb_gate_hc_, vb_mixed_, T, H, hc, ps);
        dense_mm(lw.hc_attn_inject, vb_xn_, vb_inj_,     hc,     hc_dim);
        kernels::launch_f32_to_fp16_batch(vb_mixed_, e_x, T * H, ps);
        if (lw.is_qsa) {
            const int n_head = static_cast<int>(cfg.head_count);
            const int n_kv   = static_cast<int>(cfg.head_count_kv);
            const int hd     = static_cast<int>(cfg.key_length);
            const int32_t* dpos = to_d0(sh_pos);
            if (!exl3_mm(lw.attn_k, e_x, vb_kraw_, T) || !exl3_mm(lw.attn_v, e_x, vb_vraw_, T)) return false;
            if (!exl3_mm(lw.attn_q, e_x, vb_qfull_, T)) return false;
            // Sequential per-token KV append + attention, exactly like decode.
            for (int t = 0; t < T; ++t) {
                const size_t o_kv = size_t(t) * n_kv * hd;
                const size_t o_q  = size_t(t) * n_head * 2 * hd;
                const size_t o_p  = size_t(t) * kernels::kQsaDecodeSplits;
                if (kv_int8_) {
                    kernels::launch_qsa_k_norm_rope_append_q8(vb_kraw_ + o_kv, vb_vraw_ + o_kv, static_cast<const float*>(lw.attn_k_norm.ptr),
                                                              k_cache_q8_[l], k_scale_q8_[l], v_cache_q8_[l], v_scale_q8_[l],
                                                              n_kv, hd, static_cast<int>(cfg.rope_dim),
                                                              dpos + t, max_seq_, cfg.rope_freq_base, eps, ps);
                    kernels::launch_qsa_q_norm_rope(vb_qfull_ + o_q, static_cast<const float*>(lw.attn_q_norm.ptr), vb_qfp16_ + size_t(t) * n_head * hd,
                                                    n_head, hd, static_cast<int>(cfg.rope_dim), dpos + t, cfg.rope_freq_base, eps, ps);
                    kernels::launch_qsa_decode_attn_gated_q8(vb_qfp16_ + size_t(t) * n_head * hd, vb_qfull_ + o_q,
                                                               k_cache_q8_[l], k_scale_q8_[l], v_cache_q8_[l], v_scale_q8_[l],
                                                               vb_qsa_part_o_ + o_p * n_head * hd, vb_qsa_part_m_ + o_p * n_head, vb_qsa_part_l_ + o_p * n_head,
                                                               vb_attn_ + size_t(t) * n_head * hd,
                                                               n_head, n_kv, hd, dpos + t, max_seq_, 1.0f / std::sqrt(float(hd)), ps);
                } else {
                    kernels::launch_qsa_k_norm_rope_append(vb_kraw_ + o_kv, vb_vraw_ + o_kv, static_cast<const float*>(lw.attn_k_norm.ptr),
                                                           k_cache_[l], v_cache_[l], n_kv, hd, static_cast<int>(cfg.rope_dim),
                                                           dpos + t, max_seq_, cfg.rope_freq_base, eps, ps);
                    kernels::launch_qsa_q_norm_rope(vb_qfull_ + o_q, static_cast<const float*>(lw.attn_q_norm.ptr), vb_qfp16_ + size_t(t) * n_head * hd,
                                                    n_head, hd, static_cast<int>(cfg.rope_dim), dpos + t, cfg.rope_freq_base, eps, ps);
                    kernels::launch_qsa_decode_attn_gated(vb_qfp16_ + size_t(t) * n_head * hd, vb_qfull_ + o_q,
                                                          k_cache_[l], v_cache_[l],
                                                          vb_qsa_part_o_ + o_p * n_head * hd, vb_qsa_part_m_ + o_p * n_head, vb_qsa_part_l_ + o_p * n_head,
                                                          vb_attn_ + size_t(t) * n_head * hd,
                                                          n_head, n_kv, hd, dpos + t, max_seq_, 1.0f / std::sqrt(float(hd)), ps);
                }
            }
            kernels::launch_f32_to_fp16_batch(vb_attn_, e_x, T * n_head * hd, ps);
            if (!exl3_mm(lw.attn_output, e_x, vb_bout_, T)) return false;
        } else {
            if (!exl3_mm(lw.attn_qkv, e_x, vb_qkv_, T)) return false;
            if (!exl3_mm(lw.attn_gate, e_x, vb_z_, T)) return false;
            const float* st_in  = parity_pool_ ? gdn_state_base(l) : gdn_state_[l];
            float*       st_out = parity_pool_ ? gdn_state_stag(l) : gdn_state_[l];
            const float* cv_in  = parity_pool_ ? gdn_conv_base(l)  : gdn_conv_state_[l];
            float*       cv_out = parity_pool_ ? gdn_conv_stag(l)  : gdn_conv_state_[l];
            if (gdn_vfuse_ && Sd == 128 && (h_v % h_k) == 0 && vb_gdn_ctr_) {
                // Fused: prep (conv+silu+L2 + expanded-layout writes + qkv save +
                // fused F32 alpha/beta GEMV) + step_norm replace the per-token
                // conv/step loops, expand_qk + memcpy2d, and all snapshot copies.
                kernels::launch_gdn_verify_prep(cv_in, cv_out, vb_qkv_, static_cast<const float*>(lw.ssm_conv1d.ptr),
                                                v_gdn_qkv_[l], nullptr, v_gdn_exp_[l],
                                                nullptr, nullptr,
                                                static_cast<const float*>(lw.ssm_alpha.ptr),
                                                static_cast<const float*>(lw.ssm_beta.ptr),
                                                vb_mixed_, H,
                                                static_cast<const float*>(lw.ssm_dt_bias.ptr),
                                                static_cast<const float*>(lw.ssm_a.ptr),
                                                v_gdn_gate_[l], v_gdn_beta_[l], vb_gdn_ctr_,
                                                T, gdn_width_, h_k, h_v, eps, true, ps);
                kernels::launch_gdn_verify_step_norm(st_in, st_out,
                                                     v_gdn_exp_[l], v_gdn_exp_[l] + V, v_gdn_exp_[l] + 2 * V,
                                                     size_t(Cexp), h_v,
                                                     v_gdn_gate_[l], v_gdn_beta_[l], vb_z_,
                                                     static_cast<const float*>(lw.ssm_norm.ptr), vb_y_,
                                                     vb_gdn_ctr_, T, h_v, Sd, eps, ps);
            } else {
                hipMemcpyAsync(v_gdn_qkv_[l], vb_qkv_, size_t(T) * gdn_width_ * sizeof(float), hipMemcpyDeviceToDevice, ps);
                kernels::launch_gdn_fused_ab_gate_batch(static_cast<const float*>(lw.ssm_alpha.ptr),
                                                        static_cast<const float*>(lw.ssm_beta.ptr),
                                                        static_cast<const float*>(lw.ssm_dt_bias.ptr),
                                                        static_cast<const float*>(lw.ssm_a.ptr),
                                                        vb_mixed_, vb_beta_, vb_ggate_, h_v, H, T, ps);
                // Sequential per-token GDN conv + recurrence, exactly like decode.
                // First token goes base -> scratch; the rest chain in place on scratch.
                for (int t = 0; t < T; ++t) {
                    const size_t o_c = size_t(t) * gdn_width_;
                    kernels::launch_gdn_conv_silu_l2(t ? cv_out : cv_in, cv_out, vb_qkv_ + o_c, static_cast<const float*>(lw.ssm_conv1d.ptr),
                                                     vb_h_ + o_c, gdn_width_, h_k, Sd, eps, ps);
                }
                // Expanded [q|k|v] rows saved for exact state replay on rollback.
                launch_exl3_expand_qk_batch(vb_h_, v_gdn_exp_[l], h_k, h_v, Sd, T, gdn_width_, size_t(Cexp), ps);
                hipMemcpy2DAsync(v_gdn_exp_[l] + 2 * V, size_t(Cexp) * sizeof(float), vb_h_ + 2 * qk,
                                 size_t(gdn_width_) * sizeof(float), size_t(V) * sizeof(float), T, hipMemcpyDeviceToDevice, ps);
                for (int t = 0; t < T; ++t) {
                    const size_t o_c = size_t(t) * gdn_width_;
                    kernels::launch_gdn_step_out_norm(t ? st_out : st_in, st_out,
                                                      v_gdn_exp_[l] + size_t(t) * Cexp,
                                                      v_gdn_exp_[l] + size_t(t) * Cexp + V,
                                                      vb_h_ + o_c + 2 * qk,
                                                      vb_ggate_ + size_t(t) * h_v,
                                                      vb_beta_  + size_t(t) * h_v,
                                                      vb_z_ + size_t(t) * V,
                                                      static_cast<const float*>(lw.ssm_norm.ptr),
                                                      vb_y_ + size_t(t) * V,
                                                      h_v, h_v, Sd, eps, ps);
                }
                hipMemcpyAsync(v_gdn_gate_[l], vb_ggate_, size_t(T) * h_v * sizeof(float), hipMemcpyDeviceToDevice, ps);
                hipMemcpyAsync(v_gdn_beta_[l], vb_beta_,  size_t(T) * h_v * sizeof(float), hipMemcpyDeviceToDevice, ps);
            }
            kernels::launch_f32_to_fp16_batch(vb_y_, e_x, T * V, ps);
            if (!exl3_mm(lw.ssm_out, e_x, vb_bout_, T)) return false;
        }
        kernels::launch_gr_write_batch(vb_R_, vb_bout_, vb_inj_, T, H, hc, ps);

        // Half 2: HC read -> Router -> grouped dual-GPU MoE -> HC write
        kernels::launch_rms_norm_grouped(vb_R_, static_cast<const float*>(lw.hc_ffn_norm.ptr), vb_xn_, H, T * hc, hc, eps, ps);
        dense_mm(lw.hc_ffn_down, vb_xn_, vb_lo_,      hc_lr,  hc_dim);
        kernels::launch_gr_down_silu_batch(vb_lo_, T, hc_lr, hc, ps);
        dense_mm(lw.hc_ffn_up,   vb_lo_, vb_gate_hc_, hc_dim, hc_lr);
        kernels::launch_gr_pre_gated_batch(vb_xn_, vb_gate_hc_, vb_mixed_, T, H, hc, ps);

        dense_mm(lw.ffn_gate_inp, vb_mixed_, vb_rlogits_, n_exp, H);
        kernels::launch_router_top10_batch(vb_rlogits_, v_to_d0(vs_rids_), v_to_d0(vs_rw_),
                                           T, n_exp, k_used, ps);
        // HybridSpec: device-side kept-prefix decision straight off the
        // layer-0 router output — rides the ev_primary_ sync, no extra stall.
        if (hybridspec_ && l == 0)
            kernels::launch_hybridspec_decide(v_to_d0(vs_rids_),
                                              hybridspec_ctl_.decide_params(T, k_used),
                                              v_to_d0(vs_hs_out_), ps);
        kernels::launch_f32_to_fp16_batch(vb_mixed_, vb_xfp16_, T * H, ps);
        hipMemcpyAsync(sh_x_fp16, vb_xfp16_, size_t(T) * H * sizeof(__half), hipMemcpyDeviceToHost, ps);

        hipEventRecord(ev_primary_, ps);
        // Inject + Shared Expert (EXL3) run while the host gathers expert rows below
        dense_mm(lw.hc_ffn_inject, vb_xn_, vb_inj_, hc, hc_dim);
        if (!exl3_mm(lw.ffn_gate_shexp, vb_xfp16_, vb_sh_g_, T) || !exl3_mm(lw.ffn_up_shexp, vb_xfp16_, vb_sh_u_, T)) return false;
        kernels::launch_swiglu(vb_sh_g_, vb_sh_u_, vb_sh_g_, T * FFN, ps);
        kernels::launch_f32_to_fp16_batch(vb_sh_g_, e_x, T * FFN, ps);
        if (!exl3_mm(lw.ffn_down_shexp, e_x, vb_sh_out_, T)) return false;
        kernels::launch_shared_gate_scale_batch(vb_mixed_, static_cast<const float*>(lw.ffn_gate_inp_shexp.ptr), vb_sh_out_, T, H, ps);
        hipEventSynchronize(ev_primary_);

        // HybridSpec router-boundary prune (layer 0 only): shrink the active
        // prefix to the device-decided valid_rows. Rows >= T become dropped
        // tail candidates — they behave like never-drafted tokens, so the
        // kept prefix stays a contiguous 0..T-1 closure and the commit replay
        // supersedes their layer-0-only state writes.
        if (hybridspec_ && l == 0) {
            const int vr = vs_hs_out_[0];
            if (vr >= 1 && vr < T) T = vr;
        }

        // Partition each token's Top-10 into Hot (R9700 VRAM) / Cold (8060S UMA)
        // in router order — identical to run_exl3_experts so the fused MoE
        // kernels produce bit-identical expert outputs vs single-token decode.
        int tok_khot[kMaxVerifyT], tok_kcold[kMaxVerifyT];
        int n_hot_t = 0, n_cold_t = 0;
        for (int t = 0; t < T; ++t) {
            int kh = 0, kc = 0;
            for (int j = 0; j < k_used; ++j) {
                const int eid = vs_rids_[t * k_used + j];
                const float w = vs_rw_[t * k_used + j];
                if (eid < 0 || eid >= n_exp) continue;
                ++expert_counts_[size_t(l) * n_exp + eid];
                if (expert_aware_ && t < kMaxVerifyT) ea_node_sets_[t].set(eid);
                if (hybridspec_ && t < kMaxVerifyT)  hs_row_sets_[t].set(eid);
                if (lw.hot_slot[eid] >= 0) {
                    sh_hot_e[t * k_used + kh] = lw.exl3_experts[eid];
                    sh_hot_w[t * k_used + kh] = w;
                    ++kh;
                } else {
                    sh_cold_e[t * k_used + kc] = lw.exl3_experts[eid];
                    sh_cold_w[t * k_used + kc] = w;
                    ++kc;
                }
            }
            tok_khot[t] = kh;
            tok_kcold[t] = kc;
            if (kh) ++n_hot_t;
            if (kc) ++n_cold_t;
        }
        if (expert_trace_fp_) {
            std::fprintf(expert_trace_fp_, "verify,%d,%d,%d,%d,%d,%d,%d,", cur_pos_, T, l, n_hot_t, n_cold_t, n_hot_t, n_cold_t);
            for (int t = 0; t < T; ++t) {
                for (int j = 0; j < k_used; ++j) {
                    const int eid = vs_rids_[t * k_used + j];
                    if (eid >= 0 && eid < n_exp)
                        std::fprintf(expert_trace_fp_, "%s%d", (t == 0 && j == 0) ? "" : ";", eid);
                }
            }
            std::fputc('\n', expert_trace_fp_);
        }

        int gh = 0, ph = 0, gc = 0, pc = 0;
        int gh_smax_gu = 0, gh_smax_dn = 0, gc_smax_gu = 0, gc_smax_dn = 0;
        if (moe_grouped) {
            // Bucket every (token, expert) pair by expert, side and split class; each
            // bucket emits <=32-row groups sharing one trellis decode.
            int n_act = 0, n_p = 0;
            for (int t = 0; t < T; ++t) {
                for (int j = 0; j < k_used; ++j) {
                    const int eid = vs_rids_[t * k_used + j];
                    if (eid < 0 || eid >= n_exp) continue;
                    const bool hot = lw.hot_slot[eid] >= 0;
                    const int key = (eid << 5) | (hot ? 16 : 0) |
                                    split_class[hot ? tok_khot[t] : tok_kcold[t]];
                    if (b_head[key] < 0) b_active[n_act++] = key;
                    b_tok[n_p] = t;
                    b_jdx[n_p] = j;
                    b_next[n_p] = b_head[key];
                    b_head[key] = n_p++;
                }
            }
            for (int i = 0; i < T * k_used; ++i) {
                sh_ghot_tpair[i] = -1;
                sh_gcold_tpair[i] = -1;
            }
            sh_ghot_off[0] = 0;
            sh_gcold_off[0] = 0;
            for (int ai = 0; ai < n_act; ++ai) {
                const int key = b_active[ai];
                int idx = b_head[key];
                b_head[key] = -1;
                const bool hot = (key >> 4) & 1;
                const int eid = key >> 5;
                const int cnt = key & 15;
                const int sgu = gu_splits[cnt];
                const int sdn = down_splits[cnt];
                Exl3Expert* ge  = hot ? sh_hot_e       : sh_cold_e;
                int32_t* goff   = hot ? sh_ghot_off    : sh_gcold_off;
                int32_t* gtok   = hot ? sh_ghot_tok    : sh_gcold_tok;
                int32_t* ggrp   = hot ? sh_ghot_grp    : sh_gcold_grp;
                int32_t* gsgu   = hot ? sh_ghot_sgu    : sh_gcold_sgu;
                int32_t* gsdn   = hot ? sh_ghot_sdn    : sh_gcold_sdn;
                int32_t* tpair  = hot ? sh_ghot_tpair  : sh_gcold_tpair;
                int& G = hot ? gh : gc;
                int& P = hot ? ph : pc;
                while (idx >= 0) {
                    const int g = G++;
                    ge[g] = lw.exl3_experts[eid];
                    gsgu[g] = sgu;
                    gsdn[g] = sdn;
                    for (int r = 0; r < 32 && idx >= 0; ++r) {
                        const int t = b_tok[idx];
                        gtok[P] = t;
                        ggrp[P] = g;
                        tpair[t * k_used + b_jdx[idx]] = P++;
                        idx = b_next[idx];
                    }
                    goff[G] = P;
                }
                if (hot) {
                    gh_smax_gu = std::max(gh_smax_gu, sgu);
                    gh_smax_dn = std::max(gh_smax_dn, sdn);
                } else {
                    gc_smax_gu = std::max(gc_smax_gu, sgu);
                    gc_smax_dn = std::max(gc_smax_dn, sdn);
                }
            }
        }

        // 8060S Cold Experts first (overlaps the R9700 shared-expert tail above)
        if (n_cold_t > 0) {
            if (!rt_.has_helper()) { err = "EXL3 cold experts require the 8060S helper"; return false; }
            hipSetDevice(rt_.helper().id);
            if (moe_grouped) {
                auto cscratch = reinterpret_cast<_Float16*>(vc_inter_);
                hipError_t st = launch_exl3_moe_grouped_gate_up_swiglu(
                    to_d1(sh_cold_e), to_d1(sh_gcold_off), to_d1(sh_gcold_tok),
                    to_d1(sh_gcold_grp), to_d1(sh_gcold_sgu), gc, pc, gc_smax_gu,
                    FFN, reinterpret_cast<const _Float16*>(to_d1(sh_x_fp16)),
                    cscratch, hs, T);
                if (st == hipSuccess)
                    st = launch_exl3_moe_grouped_down_weighted(
                        to_d1(sh_cold_e), to_d1(sh_gcold_off), to_d1(sh_gcold_grp),
                        to_d1(sh_gcold_sdn), gc, pc, gc_smax_dn, H, cscratch,
                        to_d1(sh_gcold_tpair), v_to_d1(vs_rw_), T, k_used,
                        to_d1(sh_cold_out), hs);
                if (!exl3_status(st, err)) { hipSetDevice(rt_.primary().id); return false; }
            } else {
                auto cscratch = reinterpret_cast<_Float16*>(h8060_inter_);
                for (int t = 0; t < T; ++t) {
                    if (!tok_kcold[t]) continue;
                    hipError_t st = launch_exl3_moe_gate_up_swiglu(
                        to_d1(sh_cold_e + t * k_used), tok_kcold[t], FFN,
                        reinterpret_cast<const _Float16*>(to_d1(sh_x_fp16) + size_t(t) * H), cscratch, hs);
                    if (st == hipSuccess)
                        st = launch_exl3_moe_down_weighted(
                            to_d1(sh_cold_e + t * k_used), tok_kcold[t], H, cscratch,
                            to_d1(sh_cold_w + t * k_used), to_d1(sh_cold_out) + size_t(t) * H, hs);
                    if (!exl3_status(st, err)) { hipSetDevice(rt_.primary().id); return false; }
                }
            }
            hipSetDevice(rt_.primary().id);
        }

        // R9700 Hot Experts (grouped fused kernels — one launch per stage)
        if (n_hot_t > 0) {
            if (moe_grouped) {
                auto hscratch = reinterpret_cast<_Float16*>(vb_hot_inter_);
                hipError_t st = launch_exl3_moe_grouped_gate_up_swiglu(
                    to_d0(sh_hot_e), to_d0(sh_ghot_off), to_d0(sh_ghot_tok),
                    to_d0(sh_ghot_grp), to_d0(sh_ghot_sgu), gh, ph, gh_smax_gu,
                    FFN, reinterpret_cast<const _Float16*>(vb_xfp16_),
                    hscratch, ps, T);
                if (st == hipSuccess)
                    st = launch_exl3_moe_grouped_down_weighted(
                        to_d0(sh_hot_e), to_d0(sh_ghot_off), to_d0(sh_ghot_grp),
                        to_d0(sh_ghot_sdn), gh, ph, gh_smax_dn, H, hscratch,
                        to_d0(sh_ghot_tpair), v_to_d0(vs_rw_), T, k_used,
                        vb_hot_out_, ps);
                if (!exl3_status(st, err)) return false;
            } else {
                auto hscratch = reinterpret_cast<_Float16*>(d_hot_inter_);
                for (int t = 0; t < T; ++t) {
                    if (!tok_khot[t]) continue;
                    hipError_t st = launch_exl3_moe_gate_up_swiglu(
                        to_d0(sh_hot_e + t * k_used), tok_khot[t], FFN,
                        reinterpret_cast<const _Float16*>(vb_xfp16_ + size_t(t) * H), hscratch, ps);
                    if (st == hipSuccess)
                        st = launch_exl3_moe_down_weighted(
                            to_d0(sh_hot_e + t * k_used), tok_khot[t], H, hscratch,
                            to_d0(sh_hot_w + t * k_used), vb_hot_out_ + size_t(t) * H, ps);
                    if (!exl3_status(st, err)) return false;
                }
            }
        }

        if (n_cold_t > 0) hipStreamSynchronize(hs);

        // fp16-convert both expert sums and fold them into the HC residual exactly
        // like decode's launch_moe_combine_and_gr_write (per token row).
        if (n_hot_t > 0)
            kernels::launch_f32_to_fp16_batch(vb_hot_out_, hot16, T * H, ps);
        if (n_cold_t > 0)
            kernels::launch_f32_to_fp16_batch(to_d0(sh_cold_out), cold16, T * H, ps);
        for (int t = 0; t < T; ++t)
            sh_flags[t] = (tok_khot[t] > 0 ? 1 : 0) | (tok_kcold[t] > 0 ? 2 : 0);
        kernels::launch_moe_combine_and_gr_write_batch(vb_sh_out_, hot16, cold16,
                                                       to_d0(sh_flags), vb_inj_, vb_R_, T, H, hc, ps);
        dbg_dump_r("lin", l, "ffn", vb_R_, T, hc_dim, ps);
        if (dflash2_.is_loaded() ||
            (dfly2_ckpt_.loaded && dfly2_ckpt_.cfg.has_tap_fusion)) {
            const int dslot = dflash2_.tap_slot_for_layer(l);
            if (dslot >= 0) {
                kernels::launch_dflash2_stream_mean(vb_R_, v_dflash_cap_, T, H, dslot, spec_tap_count(), ps);
            }
        }
    }

    // Final HC collapse -> LM Head -> Argmax (batched, bit-identical kernels)
    hipMemcpyAsync(v_R_out_, vb_R_, size_t(T) * hc_dim * sizeof(float), hipMemcpyDeviceToDevice, ps);
    const int vocab = static_cast<int>(tok_.vocab_size());
    kernels::launch_rms_norm_grouped(vb_R_, static_cast<const float*>(w_out_hc_norm_.ptr), vb_xn_, H, T * hc, hc, eps, ps);
    dense_mm(w_out_hc_down_, vb_xn_, vb_lo_,     hc_lr,  hc_dim);
    kernels::launch_gr_down_silu_batch(vb_lo_, T, hc_lr, hc, ps);
    dense_mm(w_out_hc_up_,   vb_lo_, vb_gate_hc_, hc_dim, hc_lr);
    kernels::launch_gr_pre_gated_batch(vb_xn_, vb_gate_hc_, vb_mixed_, T, H, hc, ps);
    kernels::launch_f32_to_fp16_batch(vb_mixed_, e_x, T * H, ps);
    bool fused_ok = false;
    if (lmhead_verify_fused()) {
        hist_flush(ps); // the fused epilogue consumes d_tok_hist_ inside the lm pass
        fused_ok = true;
        for (int off = 0; off < T; off += 8) {
            const int mm = std::min(8, T - off);
            hipError_t st = launch_exl3_lmhead_argmax(
                w_output_.matrix,
                reinterpret_cast<const _Float16*>(e_x + size_t(off) * H), mm,
                d_ban_mask_, ban_penalty_,
                (sampling_.repeat_penalty > 1.0f) ? d_tok_hist_ : nullptr,
                sampling_.repeat_penalty, v_to_d0(vs_preds_) + off, ps);
            if (st == hipErrorNotSupported) { fused_ok = false; break; } // UKA_SPLITS-forced K split
            if (!exl3_status(st, err)) return false;
        }
    }
    if (!fused_ok) {
        for (int off = 0; off < T; off += 8) {
            const int mm = std::min(8, T - off);
            hipError_t st = launch_exl3_gemv_f16(w_output_.matrix,
                                                 reinterpret_cast<const _Float16*>(e_x + size_t(off) * H),
                                                 v_logits_ + size_t(off) * vocab,
                                                 reinterpret_cast<_Float16*>(e_xr), mm, ps);
            if (!exl3_status(st, err)) return false;
        }
        kernels::launch_argmax_f32_batch(v_logits_, T, vocab, v_to_d0(vs_preds_), ps, d_ban_mask_, ban_penalty_);
    }
    last_verify_fused_ = fused_ok;
    spin_wait(ps, ev_primary_);

    out_preds.resize(T);
    for (int t = 0; t < T; ++t) out_preds[t] = vs_preds_[t];
    if (expert_aware_) expert_refresh_step_union(T);
    if (hybridspec_) {
        // Calibrator feedback: the measured all-layer marginal cost of the
        // kept prefix vs the layer-0-only prediction the kernel reported.
        float l0_ms = 0.0f;
        std::memcpy(&l0_ms, &vs_hs_out_[1], sizeof(float));
        ExpertSet uni;
        double actual_ms = 0.0;
        for (int t = 0; t < T; ++t) {
            actual_ms += hybridspec_ctl_.marginal_ms(hs_row_sets_[t], uni);
            uni.or_inplace(hs_row_sets_[t]);
        }
        hybridspec_ctl_.observe_cost(l0_ms, actual_ms);
    }
    cur_pos_ += T;
    return true;
}

void UkaEngine::rollback_verified_state(int pos0, int n_keep, const int32_t ple_prev_snap[2], const std::vector<int32_t>& toks, hipStream_t ps) {
    const auto& cfg = model_.config();
    const int H        = static_cast<int>(cfg.embedding_length);
    const int hc       = static_cast<int>(cfg.hc_count);
    const int hc_dim   = H * hc;
    const int n_layers = static_cast<int>(cfg.block_count);
    const float eps    = cfg.rms_eps;
    const int S        = static_cast<int>(cfg.ssm_state_size);
    const int h_k      = static_cast<int>(cfg.ssm_group_count);
    const int h_v      = static_cast<int>(cfg.ssm_time_step_rank);

    // Parity State Pool: the base slot survived verify untouched, so there is
    // nothing to copy back — replay the kept prefix base -> scratch on the
    // dedicated commit stream (overlapped with the next draft on ps), record
    // ev_gdn_commit_, then flip gdn_parity_ so scratch becomes the new base.
    // Legacy mode restores the snapshots and replays in place on ps.
    const bool pooled = parity_pool_ && gdn_commit_stream_;
    hipStream_t cs = ps;
    if (pooled) {
        cs = gdn_commit_stream_;
        hipEventRecord(ev_gdn_pre_, ps);
        hipStreamWaitEvent(cs, ev_gdn_pre_, 0);
    }

    // 1. Restore PLE history + replay n_keep steps
    hipMemcpyAsync(ple_hist_dev_, ple_hist_snap_, size_t(hc_dim) * 9 * sizeof(float), hipMemcpyDeviceToDevice, cs);
    for (int t = 0; t < n_keep; ++t) {
        kernels::launch_ple_history_advance(ple_hist_dev_, v_ple_norm_ + size_t(t) * hc_dim, hc_dim, cs);
    }
    ple_prev_[0] = ple_prev_snap[0];
    ple_prev_[1] = ple_prev_snap[1];
    for (int t = 0; t < n_keep; ++t) {
        ple_prev_[0] = ple_prev_[1];
        ple_prev_[1] = toks[t];
    }

    // 2. GDN conv + recurrent state replay of the exact n_keep accepted steps
    //    (0 weight reads, ~0.35 ms on the commit stream when pooled).
    for (int l = 0; l < n_layers; ++l) {
        if (layers_[l].is_qsa) continue;
        const float* st_in = gdn_state_[l];
        float*       st_out = gdn_state_[l];
        const float* cv_in = gdn_conv_state_[l];
        float*       cv_out = gdn_conv_state_[l];
        if (pooled) {
            st_in  = gdn_state_base(l); st_out = gdn_state_stag(l);
            cv_in  = gdn_conv_base(l);  cv_out = gdn_conv_stag(l);
        } else {
            hipMemcpyAsync(gdn_conv_state_[l], gdn_conv_snap_[l],
                           size_t(gdn_width_) * (cfg.ssm_conv_kernel - 1) * sizeof(float),
                           hipMemcpyDeviceToDevice, cs);
            hipMemcpyAsync(gdn_state_[l], gdn_state_snap_[l],
                           size_t(S) * h_v * S * sizeof(float),
                           hipMemcpyDeviceToDevice, cs);
        }
        if (exl3_) {
            // Saved rows are already in the expanded [q(h_v) | k(h_v) | v(h_v)]
            // layout; replay with the same single-token kernels decode uses.
            // First token goes base -> scratch; the rest chain in place.
            for (int t = 0; t < n_keep; ++t) {
                kernels::launch_gdn_conv_silu_l2(t ? cv_out : cv_in, cv_out, v_gdn_qkv_[l] + size_t(t) * gdn_width_,
                                                 static_cast<const float*>(layers_[l].ssm_conv1d.ptr),
                                                 vb_h_, gdn_width_, h_k, S, eps, cs);
                kernels::launch_gdn_step_out_norm(t ? st_out : st_in, st_out,
                                                  v_gdn_exp_[l] + size_t(t) * 3 * S * h_v,
                                                  v_gdn_exp_[l] + size_t(t) * 3 * S * h_v + S * h_v,
                                                  v_gdn_exp_[l] + size_t(t) * 3 * S * h_v + 2 * S * h_v,
                                                  v_gdn_gate_[l] + size_t(t) * h_v,
                                                  v_gdn_beta_[l] + size_t(t) * h_v,
                                                  vb_z_, static_cast<const float*>(layers_[l].ssm_norm.ptr),
                                                  vb_y_, h_v, h_v, S, eps, cs);
            }
        } else if (use_gguf_decode_order()) {
            const auto& lw = layers_[l];
            const int qk = S * h_k;
            for (int t = 0; t < n_keep; ++t) {
                const size_t off = size_t(t) * gdn_width_;
                const float* packed = v_gdn_h_[l] + off;
                kernels::launch_gdn_conv_silu_l2(t ? cv_out : cv_in, cv_out, v_gdn_qkv_[l] + off,
                    static_cast<const float*>(lw.ssm_conv1d.ptr), vb_h_, gdn_width_, h_k, S, eps, cs);
                kernels::launch_gdn_step_out_norm(t ? st_out : st_in, st_out, packed, packed + qk,
                    packed + 2 * qk, v_gdn_gate_[l] + size_t(t) * h_v, v_gdn_beta_[l] + size_t(t) * h_v,
                    vb_z_, static_cast<const float*>(lw.ssm_norm.ptr), vb_y_, h_k, h_v, S, eps, cs);
            }
        } else {
            kernels::launch_gdn_chunk_conv_silu_l2(cv_in, cv_out, v_gdn_qkv_[l],
                                                   static_cast<const float*>(layers_[l].ssm_conv1d.ptr),
                                                   vb_h_, n_keep, gdn_width_, h_k, S, eps, cs);
            kernels::launch_gdn_chunk_step_out_norm(st_in, st_out, v_gdn_h_[l], v_gdn_gate_[l], v_gdn_beta_[l],
                                                    vb_z_, static_cast<const float*>(layers_[l].ssm_norm.ptr), vb_y_,
                                                    n_keep, gdn_width_, h_k, h_v, S, eps, cs);
        }
    }
    if (pooled) {
        hipEventRecord(ev_gdn_commit_, cs);
        // The scratch slot now holds the committed state: flip so the next
        // verify/decode sees it as the new base. GDN work on other streams
        // gates on ev_gdn_commit_ via gdn_commit_wait().
        gdn_parity_ ^= 1;
    }
    cur_pos_ = pos0 + n_keep;
}

ExpertSet UkaEngine::hot_resident_mask() const {
    // Hot residency is per layer; price an expert id as hot when it is
    // R9700-resident in at least half of the MoE layers.
    const int n_layers = static_cast<int>(model_.config().block_count);
    const int n_exp    = static_cast<int>(model_.config().expert_count);
    ExpertSet hot_mask;
    for (int eid = 0; eid < n_exp && eid < kExpertBits; ++eid) {
        int cnt = 0;
        for (int l = 0; l < n_layers; ++l)
            if (eid < static_cast<int>(layers_[l].hot_slot.size()) &&
                layers_[l].hot_slot[eid] >= 0) ++cnt;
        if (cnt * 2 >= n_layers) hot_mask.set(eid);
    }
    return hot_mask;
}

void UkaEngine::expert_refresh_step_union(int n_rows) {
    expert_step_union_.clear();
    for (int t = 0; t < n_rows && t < kMaxVerifyT; ++t)
        expert_step_union_.or_inplace(ea_node_sets_[t]);
}

void UkaEngine::expert_note_accepted(const int32_t* toks, int n_keep) {
    expert_note_accepted_idx(nullptr, toks, n_keep);
}

void UkaEngine::expert_note_accepted_idx(const int32_t* rows, const int32_t* toks, int n) {
    for (int i = 0; i < n; ++i) {
        const int r = rows ? rows[i] : i;
        if (r < 0 || r >= kMaxVerifyT) continue;
        const ExpertSet& obs = ea_node_sets_[r];
        if (!obs.any()) continue;
        expert_tracker_.commit(obs);
        tok_experts_[toks[i]] = obs;
        expert_global_.or_inplace(obs);
    }
}

bool UkaEngine::set_tree_spec(int nodes, std::string& err) {
    if (!dflash2_.is_loaded()) { err = "--tree-spec requires --dflash2"; return false; }
    if (!exl3_ && w_token_embd_.type != TensorType::Q8_0 && w_token_embd_.type != TensorType::Q5_K) {
        err = "--tree-spec on GGUF requires a Q8_0 or Q5_K token embedding";
        return false;
    }
    const bool evict = tree_evict_requested();
    const auto set = evict ? tree_evict_set() : TreeEvictSet::Legacy;
    const char* pre_capture = std::getenv("UKA_TREE_PRECAPTURE");
    if (evict || (pre_capture && std::string_view(pre_capture) == "1")) {
        hipSetDevice(rt_.primary().id);
        if (!dflash2_.pre_capture_per_N(0, rt_.primary_stream(), err, tree_evict_verify_nodes(set),
                                        set != TreeEvictSet::Legacy)) return false;
    }
    tree_evict_ = evict;
    tree_evict_set_ = set;
    tree_nodes_ = std::clamp(nodes, 2, kMaxVerifyT);
    DForkTreeParams& dp = dfork_.params_mut();
    dp.max_nodes  = tree_nodes_ - 1;
    dp.beam_width = kMaxTreeNodes - 1; // W >= B keeps the top-B selection exact
    dp.max_forks  = kMaxTreeNodes - 1;
    dp.selector_gamma = 0.0;
    if (env_flag_default_on(std::getenv("UKA_TREE_SELECTOR"))) {
        const char* value = std::getenv("UKA_TREE_SELECTOR_GAMMA");
        char* end = nullptr;
        const float gamma = value ? std::strtof(value, &end) : 0.5f;
        if ((value && (end == value || *end != '\0')) || !std::isfinite(gamma) || gamma < 0.0f) {
            err = "UKA_TREE_SELECTOR_GAMMA requires a finite nonnegative number";
            return false;
        }
        dp.selector_gamma = gamma;
    }
    tree_spec_ = true;

    // A4B Japanese missing-candidate graft (UKA_TREE_JP_GRAFT=1). This is a
    // CPU-only draft-proposal perturbation: no target rows/kernels change.
    // Default-off keeps both the PMI stream and the tree construction exactly
    // on the legacy path.
    dp.jp_graft = JpGraftParams::from_env();
    if (dp.jp_graft.enabled) {
        if (dp.jp_graft.static_suffix && dp.jp_graft.suffix_tokens.empty() &&
            dp.jp_graft.max_table > 0) {
            dp.jp_graft.suffix_tokens = collect_jp_suffix_token_ids(
                tok_.vocab_size(), [&](int32_t id) { return tok_.decode(id); },
                dp.jp_graft.max_table);
        }
        std::fprintf(stderr,
                     "[uka] JP trigram graft ON (width=%d, dynamic=%d, static=%d table=%zu, "
                     "min_count=%u, qscale=%.2f/%.2f, trigger=%.2f)\n",
                     dp.jp_graft.width, dp.jp_graft.dynamic_trigram ? 1 : 0,
                     dp.jp_graft.static_suffix ? 1 : 0, dp.jp_graft.suffix_tokens.size(),
                     dp.jp_graft.min_count, dp.jp_graft.qscale, dp.jp_graft.static_qscale,
                     dp.jp_graft.static_trigger);
    }

    // Expert-aware DForkTree scoring (UKA_EXPERT_AWARE=1; off by default and
    // bit-identical to the legacy path when off): predicted expert footprints
    // penalize draft nodes that would fetch non-resident experts during
    // verify. UKA_EXPERT_LAMBDA sets the penalty weight (default 0.05),
    // UKA_EXPERT_W_HOT / UKA_EXPERT_W_COLD the residency weights (1.0 / 4.0).
    expert_aware_ = std::getenv("UKA_EXPERT_AWARE") != nullptr;
    if (expert_aware_) {
        if (const char* e = std::getenv("UKA_EXPERT_LAMBDA")) dp.lambda_expert = std::atof(e);
        else dp.lambda_expert = 0.05f;
        if (const char* e = std::getenv("UKA_EXPERT_W_HOT"))  dfork_.expert_cost().w_hot  = float(std::atof(e));
        if (const char* e = std::getenv("UKA_EXPERT_W_COLD")) dfork_.expert_cost().w_cold = float(std::atof(e));
        const ExpertSet hot_mask = hot_resident_mask();
        dfork_.expert_cost().hot = hot_mask;
        expert_tracker_.set_hot_mask(hot_mask);
        expert_tracker_.reset();
        tok_experts_.clear();
        expert_global_.clear();
        expert_pending_.clear();
        expert_step_union_.clear();
        for (auto& s : ea_node_sets_) s.clear();
        std::fprintf(stderr, "[uka] expert-aware speculation ON (lambda=%.3f, w_hot=%.2f, w_cold=%.2f, hot_ids=%d)\n",
                     dp.lambda_expert, dfork_.expert_cost().w_hot, dfork_.expert_cost().w_cold,
                     hot_mask.popcount());
    }
    return true;
}

bool UkaEngine::ensure_tree_scratch(std::string& err) {
    if (tree_ready_) return true;
    if (!verify_ready_) { err = "tree spec requires verify scratch"; return false; }
    const auto& cfg = model_.config();
    const int h_v      = static_cast<int>(cfg.ssm_time_step_rank);
    const int Sd       = static_cast<int>(cfg.ssm_state_size);
    const int hc_dim   = static_cast<int>(cfg.embedding_length) * static_cast<int>(cfg.hc_count);
    const int n_kv     = static_cast<int>(cfg.head_count_kv);
    const int hd       = static_cast<int>(cfg.key_length);
    const int H        = static_cast<int>(cfg.embedding_length);
    hipSetDevice(rt_.primary().id);
    auto alloc_v = [&](auto*& p, size_t cnt) -> bool {
        return alloc_vram(p, cnt, verify_vram_allocs_, err);
    };
    // Per-node staged [state Sd*h_v*Sd | conv gdn_width_*(k-1)] shared across all
    // GDN layers: each layer's pass fully consumes the staged slots and the
    // commit replays the accepted path from the persisted per-layer inputs,
    // so ~26 MB total suffices instead of ~26 MB per GDN layer.
    const size_t st_elems  = size_t(Sd) * h_v * Sd;
    const size_t cv_elems  = size_t(gdn_width_) * (cfg.ssm_conv_kernel - 1);
    if (!alloc_v(v_tree_gdn_, size_t(kMaxVerifyT) * (st_elems + cv_elems))) {
        free_verify_scratch(); return false;
    }
    // Per-node ancestor KV table: each node's transformed K/V in its own slot,
    // gathered by anc_map during the single-pass tree attention — the committed
    // ring is read directly, so no [committed | path tail] scratch-ring copy
    // (or DFS re-append) is needed anymore.
    if (kv_int8_) {
        if (!alloc_v(v_qsa_anc_k8_, size_t(kMaxVerifyT) * n_kv * hd) ||
            !alloc_v(v_qsa_anc_v8_, size_t(kMaxVerifyT) * n_kv * hd) ||
            !alloc_v(v_qsa_anc_ks_, size_t(kMaxVerifyT) * n_kv * (hd / 32)) ||
            !alloc_v(v_qsa_anc_vs_, size_t(kMaxVerifyT) * n_kv * (hd / 32))) {
            free_verify_scratch();
            return false;
        }
    } else {
        if (!alloc_v(v_qsa_anc_k_, size_t(kMaxVerifyT) * n_kv * hd) ||
            !alloc_v(v_qsa_anc_v_, size_t(kMaxVerifyT) * n_kv * hd)) {
            free_verify_scratch();
            return false;
        }
    }
    if (decode_index_enabled_ &&
        (!alloc_v(v_idx_q16_, size_t(kMaxVerifyT) * 4 * 128) ||
         !alloc_v(v_idx_tiles_, size_t(kMaxVerifyT) * kernels::kMaxSparseTiles))) {
        free_verify_scratch();
        return false;
    }
    if (!alloc_v(v_ple_hist_, size_t(kMaxVerifyT) * hc_dim * 9)) { free_verify_scratch(); return false; }
    if (!alloc_v(v_tree_gather_, size_t(kMaxVerifyT) * size_t(spec_tap_width(H)))) { free_verify_scratch(); return false; }
    tree_ready_ = true;
    return true;
}

// Forward all N = spec.n_nodes tree rows through the EXL3 target model in ONE
// topological single pass per kernel: each launch iterates nodes in node order
// (topological — parents precede children) with the owning thread/wave reading
// the parent's staged state, and QSA gathers each node's ancestor path from a
// per-node KV table plus the committed ring via anc_map — the same byte stream
// and reduction order as the per-token kernels, so each node's outputs are
// bit-identical to a linear verify of that path. PLE keeps a staged per-node
// history; the committed ring/state/hist stay read-only and commit_tree_state
// installs the accepted path.
bool UkaEngine::verify_tree_exl3(const TreeSpec& spec, std::vector<int32_t>& out_preds, std::string& err) {
    const int N = spec.n_nodes;
    if (N < 1 || N > kMaxVerifyT) { err = "tree verify: bad node count"; return false; }
    if (expert_aware_)
        for (int t = 0; t < N; ++t) ea_node_sets_[t].clear();
    const auto& cfg = model_.config();
    const int H        = static_cast<int>(cfg.embedding_length);
    const int FFN      = static_cast<int>(cfg.expert_ffn_length);
    const int hc       = static_cast<int>(cfg.hc_count);
    const int hc_dim   = H * hc;
    const int hc_lr    = static_cast<int>(cfg.hc_low_rank);
    const int k_used   = static_cast<int>(cfg.expert_used_count);
    const int n_exp    = static_cast<int>(cfg.expert_count);
    const int n_layers = static_cast<int>(cfg.block_count);
    const int Sd       = static_cast<int>(cfg.ssm_state_size);
    const int h_k      = static_cast<int>(cfg.ssm_group_count);
    const int h_v      = static_cast<int>(cfg.ssm_time_step_rank);
    const int V        = static_cast<int>(cfg.ssm_inner_size);
    const int qk       = Sd * h_k;
    const int Cexp     = 3 * V;
    const float eps    = cfg.rms_eps;
    const size_t max_pairs = size_t(kMaxVerifyT) * k_used;

    hipSetDevice(rt_.primary().id);
    hipStream_t ps = rt_.primary_stream();
    hipStream_t hs = rt_.helper_stream();
    // Order behind any in-flight async commit replay.
    gdn_commit_wait(ps);

    if (!ensure_prefill_scratch(512, err)) return false;
    PfScratch& S = pf_scr_;
    __half* e_x = S.exl3_x;
    __half* e_xr = S.exl3_xr;
    __half* e_hh = S.exl3_hh;
    SharedBuffer& pf_shared = S.shared;
    void *pfs_d0 = S.pfs_d0, *pfs_d1 = S.pfs_d1;

    uint8_t* psp = static_cast<uint8_t*>(pf_shared.host_ptr);
    auto ptake = [&](size_t bytes) -> void* {
        void* p = psp;
        psp += (bytes + 63) & ~size_t(63);
        return p;
    };
    auto to_d0 = [&](auto* hp) {
        auto off = reinterpret_cast<uintptr_t>(hp) - reinterpret_cast<uintptr_t>(pf_shared.host_ptr);
        return reinterpret_cast<decltype(hp)>(static_cast<uint8_t*>(pfs_d0) + off);
    };
    auto to_d1 = [&](auto* hp) {
        auto off = reinterpret_cast<uintptr_t>(hp) - reinterpret_cast<uintptr_t>(pf_shared.host_ptr);
        return reinterpret_cast<decltype(hp)>(static_cast<uint8_t*>(pfs_d1) + off);
    };
    auto v_to_d0 = [&](auto* hp) {
        auto off = reinterpret_cast<uintptr_t>(hp) - reinterpret_cast<uintptr_t>(v_shared_.host_ptr);
        return reinterpret_cast<decltype(hp)>(static_cast<uint8_t*>(vs_d0_) + off);
    };
    auto v_to_d1 = [&](auto* hp) {
        auto off = reinterpret_cast<uintptr_t>(hp) - reinterpret_cast<uintptr_t>(v_shared_.host_ptr);
        return reinterpret_cast<decltype(hp)>(static_cast<uint8_t*>(vs_d1_) + off);
    };

    __half*     sh_x_fp16   = static_cast<__half*>(ptake(size_t(kMaxVerifyT) * H * sizeof(__half)));
    Exl3Expert* sh_hot_e    = static_cast<Exl3Expert*>(ptake(max_pairs * sizeof(Exl3Expert)));
    Exl3Expert* sh_cold_e   = static_cast<Exl3Expert*>(ptake(max_pairs * sizeof(Exl3Expert)));
    float*      sh_hot_w    = static_cast<float*>(ptake(max_pairs * sizeof(float)));
    float*      sh_cold_w   = static_cast<float*>(ptake(max_pairs * sizeof(float)));
    int32_t*    sh_ghot_off    = static_cast<int32_t*>(ptake((max_pairs + 1) * sizeof(int32_t)));
    int32_t*    sh_gcold_off   = static_cast<int32_t*>(ptake((max_pairs + 1) * sizeof(int32_t)));
    int32_t*    sh_ghot_tok    = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_gcold_tok   = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_ghot_grp    = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_gcold_grp   = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_ghot_sgu    = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_ghot_sdn    = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_gcold_sgu   = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_gcold_sdn   = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_ghot_tpair  = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    int32_t*    sh_gcold_tpair = static_cast<int32_t*>(ptake(max_pairs * sizeof(int32_t)));
    float*      sh_cold_out = static_cast<float*>(ptake(size_t(kMaxVerifyT) * H * sizeof(float)));
    int32_t*    sh_flags    = static_cast<int32_t*>(ptake(size_t(kMaxVerifyT) * sizeof(int32_t)));
    int32_t*    sh_toks     = static_cast<int32_t*>(ptake(size_t(kMaxVerifyT) * sizeof(int32_t)));
    __half*     hot16       = e_hh;
    __half*     cold16      = exl3_ ? e_hh + size_t(kMaxVerifyT) * H : nullptr;

    auto exl3_mm = [&](const DeviceTensor& w, const __half* x, float* y, int m) -> bool {
        for (int off = 0; off < m; off += 8) {
            const int mm = std::min(8, m - off);
            hipError_t st = launch_exl3_gemv_f16(
                w.matrix, reinterpret_cast<const _Float16*>(x) + size_t(off) * w.matrix.cols,
                y + size_t(off) * w.matrix.rows, reinterpret_cast<_Float16*>(e_xr), mm, ps);
            if (!exl3_status(st, err)) return false;
        }
        return true;
    };
    auto dense_mm = [&](const DeviceTensor& w, const float* x, float* y, int rows, int cols) {
        kernels::launch_gemm(w.type, w.ptr, x, y, N, rows, cols, ps);
    };
    // Projection dispatch shared by the tree body: EXL3 keeps the decode-identical
    // fp16 Trellis GEMV path; GGUF uses the quantized dense kernels on the f32 row.
    auto proj_mm = [&](const DeviceTensor& w, const float* x32, const __half* x16,
                       float* y, int rows, int cols) -> bool {
        if (exl3_) return exl3_mm(w, x16, y, N);
        dense_mm(w, x32, y, rows, cols);
        return true;
    };
    auto spin_wait = [](hipStream_t st, hipEvent_t ev) {
        hipEventRecord(ev, st);
        while (hipEventQuery(ev) == hipErrorNotReady) _mm_pause();
    };
    // Tree verify never writes the committed KV ring directly; the accepted
    // path (including indexer pooled keys) is replayed by commit_tree_state.

    // Per-node PLE contexts resolved along ancestor paths (root falls back to
    // committed ple_prev_ exactly like the linear path).
    {
        int32_t ctx[kMaxTreeNodes][3];
        const int32_t committed[2] = {ple_prev_[1], ple_prev_[0]}; // newest first
        kernels::tree_ple_contexts(spec, committed, static_cast<int32_t>(cfg.ple_eos_token_id), &ctx[0][0]);
        for (int i = 0; i < N; ++i) compute_ple_ctx(ctx[i], vs_ple_host_ + size_t(i) * H);
    }
    hipMemcpyAsync(vb_ple_emb_, vs_ple_host_, size_t(N) * H * sizeof(float), hipMemcpyHostToDevice, ps);
    for (int i = 0; i < N; ++i) {
        sh_toks[i]     = spec.tokens[i];
        vs_posids_[i]  = spec.position_ids[i];
        vs_parent_[i]  = spec.parent[i];
    }
    // anc_map[i][d] = node index at depth d on node i's ancestor path (self at
    // d = depth[i]): positions base_pos+d gather table row anc_map[i][d].
    for (int i = 0; i < N; ++i) {
        int a = i;
        for (int d = spec.depth[i]; d >= 0; --d) {
            vs_anc_path_[i * kMaxTreeNodes + d] = a;
            a = spec.parent[a];
        }
    }
    const int32_t* d_posids = v_to_d0(vs_posids_);
    const int32_t* d_parent = v_to_d0(vs_parent_);
    const int32_t* d_ancmap = v_to_d0(vs_anc_path_);
    if (exl3_) {
        launch_exl3_embed_batch_hc(static_cast<const uint16_t*>(w_token_embd_.ptr),
                                   to_d0(sh_toks), vb_R_, N, H, hc, ps);
    } else if (w_token_embd_.type == TensorType::Q5_K) {
        kernels::launch_embed_q5_k_to_hc_batch(w_token_embd_.ptr, to_d0(sh_toks), vb_R_, N, H, hc, ps);
    } else {
        kernels::launch_embed_q8_0_to_hc_batch(w_token_embd_.ptr, to_d0(sh_toks), vb_R_, N, H, hc, ps);
    }

    const bool moe_grouped = !std::getenv("UKA_EXL3_MOE_PERTOKEN");
    std::vector<int32_t> b_head_vec(size_t(n_exp) * 32, -1);
    int32_t* b_head = b_head_vec.data();
    std::vector<int32_t> b_active(max_pairs), b_next(max_pairs),
        b_tok(max_pairs), b_jdx(max_pairs);
    auto moe_pick = [](int blocks, int cols, int target, const char* env) {
        int splits = 1;
        if (blocks < target && cols >= 256) {
            splits = (target + blocks - 1) / blocks;
            const int bound = cols / 256;
            if (splits > bound) splits = bound;
            if (splits > 32) splits = 32;
        }
        if (const char* e = std::getenv(env)) splits = std::atoi(e) < 1 ? 1 : std::atoi(e);
        return splits;
    };
    auto moe_splits_gu = [&](int cnt) {
        return moe_pick((FFN / 128) * cnt * 2, 4096, 640, "UKA_PREP_SPLITS");
    };
    auto moe_splits_dn = [&](int cnt) {
        return moe_pick((H / 128) * cnt, 4096, 160, "UKA_DOWN_SPLITS");
    };
    int split_class[16]{}, gu_splits[16]{}, down_splits[16]{};
    for (int c = 1; c <= k_used; ++c) {
        gu_splits[c] = moe_splits_gu(c);
        down_splits[c] = moe_splits_dn(c);
        int rep = 1;
        while (gu_splits[rep] != gu_splits[c] || down_splits[rep] != down_splits[c]) ++rep;
        split_class[c] = rep;
    }

    for (int l = 0; l < n_layers; ++l) {
        const auto& lw = layers_[l];

        if (std::getenv("UKA_TREE_ADUMP") && l < 12) {
            hipStreamSynchronize(ps);
            auto h64 = [](const float* row, int cnt) {
                uint64_t h = 1469598103934665603ULL;
                for (int i = 0; i < cnt; ++i) {
                    uint32_t u; std::memcpy(&u, &row[i], 4);
                    h = (h ^ u) * 1099511628211ULL;
                }
                return h;
            };
            std::vector<float> rb_(size_t(N) * H);
            hipMemcpy(rb_.data(), vb_R_, rb_.size() * 4, hipMemcpyDeviceToHost);
            std::fprintf(stderr, "[HID] l=%d ple=%d ", l, int(lw.has_ple));
            for (int n = 0; n < N; ++n)
                std::fprintf(stderr, "%016llx,", (unsigned long long)h64(rb_.data() + size_t(n) * H, H));
            std::fprintf(stderr, "\n");
        }

        // Per-node staged PLE history: node n's conv window is the committed
        // history replayed with its ancestors' norms — same math as the linear
        // verify's sequential ple_token_step chain. Committed hist stays
        // read-only; commit_tree_state advances it along the accepted path.
        if (lw.has_ple) {
            dense_mm(lw.ple_key,   vb_ple_emb_, vb_ple_key_, hc_dim, H);
            dense_mm(lw.ple_value, vb_ple_emb_, vb_ple_val_, H,      H);
            kernels::launch_rms_norm_grouped(vb_ple_key_, static_cast<const float*>(lw.ple_norm_key.ptr),
                                             vb_ple_key_, H, N * hc, hc, eps, ps);
            const size_t hist_elems = size_t(hc_dim) * 9;
            for (int n = 0; n < N; ++n) {
                const int par = spec.parent[n];
                hipMemcpyAsync(v_ple_hist_ + size_t(n) * hist_elems,
                               par < 0 ? ple_hist_dev_ : v_ple_hist_ + size_t(par) * hist_elems,
                               hist_elems * sizeof(float), hipMemcpyDeviceToDevice, ps);
                kernels::launch_ple_token_step(vb_R_ + size_t(n) * hc_dim, vb_ple_key_ + size_t(n) * hc_dim,
                                               vb_ple_val_ + size_t(n) * H,
                                               static_cast<const float*>(lw.ple_norm_query.ptr),
                                               static_cast<const float*>(lw.ple_norm_conv.ptr),
                                               static_cast<const float*>(lw.ple_conv1d.ptr),
                                               v_ple_hist_ + size_t(n) * hist_elems,
                                               vb_ple_gated_ + size_t(n) * hc_dim,
                                               v_ple_norm_ + size_t(n) * hc_dim,
                                               1, H, hc, eps, ps);
            }
        }

        // Half 1: HC read -> GDN or QSA -> HC write
        kernels::launch_rms_norm_grouped(vb_R_, static_cast<const float*>(lw.hc_attn_norm.ptr), vb_xn_, H, N * hc, hc, eps, ps);
        dense_mm(lw.hc_attn_down,   vb_xn_, vb_lo_,      hc_lr,  hc_dim);
        kernels::launch_gr_down_silu_batch(vb_lo_, N, hc_lr, hc, ps);
        dense_mm(lw.hc_attn_up,     vb_lo_, vb_gate_hc_, hc_dim, hc_lr);
        if (exl3_) {
            kernels::launch_gr_pre_gated_batch_fp16(vb_xn_, vb_gate_hc_, vb_mixed_, e_x, N, H, hc, ps);
        } else {
            kernels::launch_gr_pre_gated_batch(vb_xn_, vb_gate_hc_, vb_mixed_, N, H, hc, ps);
        }
        dense_mm(lw.hc_attn_inject, vb_xn_, vb_inj_, hc, hc_dim);
        if (lw.is_qsa) {
            const int n_head = static_cast<int>(cfg.head_count);
            const int n_kv   = static_cast<int>(cfg.head_count_kv);
            const int hd     = static_cast<int>(cfg.key_length);
            // Raw K/V persist into per-layer buffers (v_qsa_rk_/v_qsa_rv_) so the
            // commit can re-append the accepted path for this layer — vb_kraw_
            // is shared across layers and would only hold the last layer's rows.
            if (!proj_mm(lw.attn_k, vb_mixed_, e_x, v_qsa_rk_[l], n_kv * hd, H) || !proj_mm(lw.attn_v, vb_mixed_, e_x, v_qsa_rv_[l], n_kv * hd, H)) return false;
            if (!proj_mm(lw.attn_q, vb_mixed_, e_x, vb_qfull_, n_head * 2 * hd, H)) return false;
            const bool tree_index = kv_int8_ && decode_index_enabled_ && decode_index_valid_ && lw.has_indexer &&
                                    idx_k_cache_[l] && v_idx_qk_[l] && v_idx_q16_ && v_idx_tiles_;
            const int idx_top_k = std::min(64, int(cfg.indexer_top_k / 32));
            if (tree_index) {
                if (!proj_mm(lw.idx_q_proj, vb_mixed_, e_x, v_idx_qk_[l], static_cast<int>((cfg.indexer_head_count + 1) * cfg.indexer_key_length), H)) return false;
                kernels::launch_qsa_tree_idx_q_norm_rope(
                    v_idx_qk_[l], static_cast<const float*>(lw.idx_q_norm.ptr), v_idx_q16_,
                    static_cast<int>(cfg.rope_dim), d_posids, cfg.rope_freq_base, eps, N, ps);
                for (int n = 0; n < N; ++n) {
                    const int n_tiles = spec.position_ids[n] / 32 + 1;
                    kernels::launch_qsa_decode_select(
                        v_idx_q16_ + size_t(n) * 4 * 128, idx_k_cache_[l], d_idx_scores_,
                        v_idx_tiles_ + size_t(n) * kernels::kMaxSparseTiles,
                        n_tiles, idx_top_k, ps, nullptr);
                }
            }
            // Single-pass tree attention: one batched append fills the
            // per-node ancestor table, then one attention launch gathers
            // committed ring rows (pos < base_pos) + each node's ancestors —
            // same byte stream the DFS re-append scratch ring provided, so
            // outputs stay bit-identical to the linear verify rows.
            static const bool tree_qsa_seq = std::getenv("UKA_TREE_QSA_SEQ") != nullptr;
            if (kv_int8_ && tree_qsa_seq) {
                // Debug bisection: old sequential semantics — re-append each
                // node's ancestor chain into the committed ring positions
                // [base_pos, base_pos+depth] (commit re-writes accepted slots)
                // then run the stock per-node decode attention.
                for (int n = 0; n < N; ++n) {
                    for (int a = n; a >= 0; a = spec.parent[a]) {
                        kernels::launch_qsa_k_norm_rope_append_q8(
                            v_qsa_rk_[l] + size_t(a) * n_kv * hd,
                            v_qsa_rv_[l] + size_t(a) * n_kv * hd,
                            static_cast<const float*>(lw.attn_k_norm.ptr),
                            k_cache_q8_[l], k_scale_q8_[l], v_cache_q8_[l], v_scale_q8_[l],
                            n_kv, hd, static_cast<int>(cfg.rope_dim),
                            d_posids + a, max_seq_, cfg.rope_freq_base, eps, ps);
                    }
                    kernels::launch_qsa_q_norm_rope(vb_qfull_ + size_t(n) * n_head * 2 * hd,
                                                    static_cast<const float*>(lw.attn_q_norm.ptr),
                                                    vb_qfp16_ + size_t(n) * n_head * hd,
                                                    n_head, hd, static_cast<int>(cfg.rope_dim), d_posids + n,
                                                    cfg.rope_freq_base, eps, ps);
                    kernels::launch_qsa_decode_attn_gated_q8(vb_qfp16_ + size_t(n) * n_head * hd,
                                                               vb_qfull_ + size_t(n) * n_head * 2 * hd,
                                                               k_cache_q8_[l], k_scale_q8_[l], v_cache_q8_[l], v_scale_q8_[l],
                                                               vb_qsa_part_o_ + size_t(n) * kernels::kQsaDecodeSplits * n_head * hd,
                                                               vb_qsa_part_m_ + size_t(n) * kernels::kQsaDecodeSplits * n_head,
                                                               vb_qsa_part_l_ + size_t(n) * kernels::kQsaDecodeSplits * n_head,
                                                               vb_attn_ + size_t(n) * n_head * hd,
                                                               n_head, n_kv, hd, d_posids + n, max_seq_,
                                                               1.0f / std::sqrt(float(hd)), ps);
                }
            } else if (kv_int8_) {
                kernels::launch_qsa_k_norm_rope_append_tree_q8(v_qsa_rk_[l], v_qsa_rv_[l],
                                                                 static_cast<const float*>(lw.attn_k_norm.ptr),
                                                                 v_qsa_anc_k8_, v_qsa_anc_ks_, v_qsa_anc_v8_, v_qsa_anc_vs_,
                                                                 n_kv, hd, static_cast<int>(cfg.rope_dim),
                                                                 d_posids, cfg.rope_freq_base, eps, N, ps);
            } else {
                kernels::launch_qsa_k_norm_rope_append_tree(v_qsa_rk_[l], v_qsa_rv_[l],
                                                              static_cast<const float*>(lw.attn_k_norm.ptr),
                                                              v_qsa_anc_k_, v_qsa_anc_v_,
                                                              n_kv, hd, static_cast<int>(cfg.rope_dim),
                                                              d_posids, cfg.rope_freq_base, eps, N, ps);
            }
            kernels::launch_qsa_q_norm_rope_tree(vb_qfull_, static_cast<const float*>(lw.attn_q_norm.ptr),
                                                   vb_qfp16_, n_head, hd, static_cast<int>(cfg.rope_dim),
                                                   d_posids, cfg.rope_freq_base, eps, N, ps);
            if (kv_int8_ && !tree_qsa_seq) {
                if (tree_index) {
                    kernels::launch_qsa_tree_attn_q8_sparse(
                        vb_qfp16_, vb_qfull_,
                        k_cache_q8_[l], k_scale_q8_[l], v_cache_q8_[l], v_scale_q8_[l],
                        v_qsa_anc_k8_, v_qsa_anc_ks_, v_qsa_anc_v8_, v_qsa_anc_vs_,
                        d_ancmap, kMaxTreeNodes, spec.base_pos,
                        v_idx_tiles_, kernels::kMaxSparseTiles, idx_top_k, static_cast<int>(cfg.indexer_top_k),
                        vb_qsa_part_o_, vb_qsa_part_m_, vb_qsa_part_l_,
                        vb_attn_, n_head, n_kv, hd, d_posids, max_seq_,
                        1.0f / std::sqrt(float(hd)), N, ps);
                } else {
                    kernels::launch_qsa_tree_attn_q8(vb_qfp16_, vb_qfull_,
                                                       k_cache_q8_[l], k_scale_q8_[l], v_cache_q8_[l], v_scale_q8_[l],
                                                       v_qsa_anc_k8_, v_qsa_anc_ks_, v_qsa_anc_v8_, v_qsa_anc_vs_,
                                                       d_ancmap, kMaxTreeNodes, spec.base_pos,
                                                       vb_qsa_part_o_, vb_qsa_part_m_, vb_qsa_part_l_,
                                                       vb_attn_, n_head, n_kv, hd, d_posids, max_seq_,
                                                       1.0f / std::sqrt(float(hd)), N, ps);
                }
            } else if (!kv_int8_) {
                kernels::launch_qsa_tree_attn(vb_qfp16_, vb_qfull_,
                                                k_cache_[l], v_cache_[l],
                                                v_qsa_anc_k_, v_qsa_anc_v_,
                                                d_ancmap, kMaxTreeNodes, spec.base_pos,
                                                vb_qsa_part_o_, vb_qsa_part_m_, vb_qsa_part_l_,
                                                vb_attn_, n_head, n_kv, hd, d_posids, max_seq_,
                                                1.0f / std::sqrt(float(hd)), N, ps);
            }
            if (exl3_) kernels::launch_f32_to_fp16_batch(vb_attn_, e_x, N * n_head * hd, ps);
            if (std::getenv("UKA_TREE_ADUMP")) {
                hipStreamSynchronize(ps);
                auto hash_f32 = [](const float* row, int cnt) {
                    uint64_t h64 = 1469598103934665603ULL;
                    for (int i = 0; i < cnt; ++i) {
                        uint32_t u; std::memcpy(&u, &row[i], 4);
                        h64 = (h64 ^ u) * 1099511628211ULL;
                    }
                    return h64;
                };
                auto hash_bytes = [](const void* p, size_t cnt) {
                    uint64_t h64 = 1469598103934665603ULL;
                    const uint8_t* b = static_cast<const uint8_t*>(p);
                    for (size_t i = 0; i < cnt; ++i) h64 = (h64 ^ b[i]) * 1099511628211ULL;
                    return h64;
                };
                std::vector<float> hb(size_t(N) * n_head * hd);
                hipMemcpy(hb.data(), vb_attn_, hb.size() * 4, hipMemcpyDeviceToHost);
                std::fprintf(stderr, "[ATTN] l=%d ", l);
                for (int n = 0; n < N; ++n)
                    std::fprintf(stderr, "%016llx,", (unsigned long long)hash_f32(hb.data() + size_t(n) * n_head * hd, n_head * hd));
                std::vector<float> kr(size_t(N) * n_kv * hd);
                hipMemcpy(kr.data(), v_qsa_rk_[l], kr.size() * 4, hipMemcpyDeviceToHost);
                std::fprintf(stderr, " rk=[");
                for (int n = 0; n < N; ++n)
                    std::fprintf(stderr, "%016llx,", (unsigned long long)hash_f32(kr.data() + size_t(n) * n_kv * hd, n_kv * hd));
                std::vector<float> vr(size_t(N) * n_kv * hd);
                hipMemcpy(vr.data(), v_qsa_rv_[l], vr.size() * 4, hipMemcpyDeviceToHost);
                std::fprintf(stderr, "] rv=[");
                for (int n = 0; n < N; ++n)
                    std::fprintf(stderr, "%016llx,", (unsigned long long)hash_f32(vr.data() + size_t(n) * n_kv * hd, n_kv * hd));
                std::vector<float> qf(size_t(N) * n_head * 2 * hd);
                hipMemcpy(qf.data(), vb_qfull_, qf.size() * 4, hipMemcpyDeviceToHost);
                std::fprintf(stderr, "] qf=[");
                for (int n = 0; n < N; ++n)
                    std::fprintf(stderr, "%016llx,", (unsigned long long)hash_f32(qf.data() + size_t(n) * n_head * 2 * hd, n_head * 2 * hd));
                std::fprintf(stderr, "]");
                if (kv_int8_) {
                    // Committed-ring fingerprint: bytes feeding the verify at
                    // positions [0, base_pos) for this layer's kv head 0.
                    const size_t ring_bytes = size_t(spec.base_pos) * hd;
                    std::vector<int8_t> rb(ring_bytes * 2);
                    hipMemcpy(rb.data(), k_cache_q8_[l], ring_bytes, hipMemcpyDeviceToHost);
                    hipMemcpy(rb.data() + ring_bytes, v_cache_q8_[l], ring_bytes, hipMemcpyDeviceToHost);
                    std::fprintf(stderr, " ring=%016llx", (unsigned long long)hash_bytes(rb.data(), rb.size()));
                }
                std::fprintf(stderr, "\n");
            }
            if (!proj_mm(lw.attn_output, vb_attn_, e_x, vb_bout_, H, n_head * hd)) return false;
        } else {
            // Single-pass tree GDN: each kernel launch covers all N nodes in
            // topological (node) order; node n reads its parent's staged
            // state/conv window — the same channel/column slice is owned by
            // the same thread/wave across nodes, so staged values are visible.
            // Identical per-node op order to the linear path → bit-identical.
            const int Sd_l = static_cast<int>(cfg.ssm_state_size);
            const size_t st_elems = size_t(Sd_l) * h_v * Sd_l;
            const size_t cv_elems = size_t(gdn_width_) * (cfg.ssm_conv_kernel - 1);
            float* st_stag = v_tree_gdn_;
            float* cv_stag = st_stag + size_t(kMaxVerifyT) * st_elems;
            static const bool tree_gdn_seq  = std::getenv("UKA_TREE_GDN_SEQ") != nullptr;
            static const bool tree_gdn_fuse = std::getenv("UKA_GDN_DECODE_FUSE") != nullptr;
            // GGUF TreeWy: closed-form triangular tree recurrence. It avoids
            // materializing every node's [h_v,S,S] state while preserving the
            // exact accepted-path commit contract. EXL3 keeps the legacy
            // bit-identical topological scan below.
            const bool use_treewy = !exl3_ && Sd_l == 128 && (h_v == 32 || h_v == 48) &&
                                    gdn_width_ == (2 * h_k + h_v) * Sd_l;
            const bool fuse_ok = !use_treewy && tree_gdn_fuse && !tree_gdn_seq && Sd_l == 128 &&
                                 (h_v % h_k) == 0 && gdn_width_ == (2 * h_k + h_v) * Sd_l &&
                                 vb_gdn_ctr_ != nullptr;
            const bool fuse_output = fuse_ok && gdn_decode_fuse_io() &&
                                     !std::getenv("UKA_TREE_ADUMP");
            if (use_treewy) {
                // GGUF alpha/beta projections are quantized tensors, unlike the
                // F32 EXL3 fused projection. Transform them with the same
                // softplus/sigmoid kernel as the linear GGUF verify path.
                dense_mm(lw.ssm_alpha, vb_mixed_, vb_alpha_, h_v, H);
                dense_mm(lw.ssm_beta,  vb_mixed_, vb_beta_,  h_v, H);
                kernels::launch_gdn_chunk_alpha_beta_gate(vb_alpha_, static_cast<const float*>(lw.ssm_dt_bias.ptr),
                                                          static_cast<const float*>(lw.ssm_a.ptr), vb_beta_, vb_ggate_,
                                                          N, h_v, ps);
                hipMemcpyAsync(v_gdn_gate_[l], vb_ggate_, size_t(N) * h_v * sizeof(float), hipMemcpyDeviceToDevice, ps);
                hipMemcpyAsync(v_gdn_beta_[l], vb_beta_,  size_t(N) * h_v * sizeof(float), hipMemcpyDeviceToDevice, ps);
            } else if (!fuse_ok) {
                kernels::launch_gdn_fused_ab_gate_batch(static_cast<const float*>(lw.ssm_alpha.ptr),
                                                        static_cast<const float*>(lw.ssm_beta.ptr),
                                                        static_cast<const float*>(lw.ssm_dt_bias.ptr),
                                                        static_cast<const float*>(lw.ssm_a.ptr),
                                                        vb_mixed_, vb_beta_, vb_ggate_, h_v, H, N, ps);
                // Persist per-layer gate/beta rows (node order) for the commit
                // replay, which recomputes the accepted path's states.
                hipMemcpyAsync(v_gdn_gate_[l], vb_ggate_, size_t(N) * h_v * sizeof(float), hipMemcpyDeviceToDevice, ps);
                hipMemcpyAsync(v_gdn_beta_[l], vb_beta_,  size_t(N) * h_v * sizeof(float), hipMemcpyDeviceToDevice, ps);
            }
            if (!proj_mm(lw.attn_gate, vb_mixed_, e_x, vb_z_, V, H)) return false;
            // The QKV GEMV writes the conv-input rows directly: the old
            // vb_qkv_ -> v_gdn_qkv_ copy is unnecessary since nothing else
            // consumes vb_qkv_.
            if (!proj_mm(lw.attn_qkv, vb_mixed_, e_x, v_gdn_qkv_[l], gdn_width_, H)) return false;
            if (fuse_ok) {
                // Fused: conv+silu+L2 + expanded-layout writes + fused
                // alpha/beta GEMV + gate/beta persist + done_ctr reset in a
                // single launch (bit-identical to the unfused sequence).
                kernels::launch_gdn_tree_verify_prep(
                    parity_pool_ ? gdn_conv_base(l) : gdn_conv_state_[l],
                    cv_stag, v_gdn_qkv_[l],
                    static_cast<const float*>(lw.ssm_conv1d.ptr),
                    v_gdn_exp_[l], d_parent,
                    static_cast<const float*>(lw.ssm_alpha.ptr),
                    static_cast<const float*>(lw.ssm_beta.ptr),
                    vb_mixed_, H,
                    static_cast<const float*>(lw.ssm_dt_bias.ptr),
                    static_cast<const float*>(lw.ssm_a.ptr),
                    v_gdn_gate_[l], v_gdn_beta_[l], vb_gdn_ctr_,
                    N, gdn_width_, h_k, h_v, eps, ps);
            } else if (use_treewy) {
                kernels::launch_treewy_conv(spec,
                    parity_pool_ ? gdn_conv_base(l) : gdn_conv_state_[l],
                    v_gdn_qkv_[l], static_cast<const float*>(lw.ssm_conv1d.ptr),
                    v_gdn_h_[l], eps, ps, h_v);
                float* tw_u = v_gdn_exp_[l];
                float* tw_scratch = tw_u + size_t(N) * V;
                kernels::launch_treewy_gdn_verify(spec, v_gdn_h_[l], v_gdn_gate_[l], v_gdn_beta_[l],
                    parity_pool_ ? gdn_state_base(l) : gdn_state_[l], vb_z_,
                    static_cast<const float*>(lw.ssm_norm.ptr), tw_scratch, tw_u, vb_y_,
                    eps, ps, h_v);
            } else if (tree_gdn_seq) {
                for (int n = 0; n < N; ++n) {
                    const int par = spec.parent[n];
                    const float* cv_in  = par < 0 ? (parity_pool_ ? gdn_conv_base(l) : gdn_conv_state_[l])
                                                  : cv_stag + size_t(par) * cv_elems;
                    float*       cv_out = cv_stag + size_t(n) * cv_elems;
                    kernels::launch_gdn_conv_silu_l2(cv_in, cv_out, v_gdn_qkv_[l] + size_t(n) * gdn_width_,
                                                     static_cast<const float*>(lw.ssm_conv1d.ptr),
                                                     vb_h_ + size_t(n) * gdn_width_, gdn_width_, h_k, Sd_l, eps, ps);
                }
            } else {
                kernels::launch_gdn_conv_silu_l2_tree(
                    parity_pool_ ? gdn_conv_base(l) : gdn_conv_state_[l],
                    cv_stag, v_gdn_qkv_[l],
                    static_cast<const float*>(lw.ssm_conv1d.ptr),
                    vb_h_, d_parent, gdn_width_, h_k, Sd_l, eps, N, ps);
            }
            if (!fuse_ok && !use_treewy) {
                launch_exl3_expand_qk_batch(vb_h_, v_gdn_exp_[l], h_k, h_v, Sd_l, N, gdn_width_, size_t(Cexp), ps);
                hipMemcpy2DAsync(v_gdn_exp_[l] + 2 * V, size_t(Cexp) * sizeof(float), vb_h_ + 2 * qk,
                                 size_t(gdn_width_) * sizeof(float), size_t(V) * sizeof(float), N, hipMemcpyDeviceToDevice, ps);
            }
            if (fuse_ok) {
                // Fused step+norm: staged-state scan + ticket handoff that
                // applies the output norm/sigmoid in the same launch.
                kernels::launch_gdn_tree_step_norm(
                    parity_pool_ ? gdn_state_base(l) : gdn_state_[l],
                    st_stag,
                    v_gdn_exp_[l], v_gdn_exp_[l] + V, v_gdn_exp_[l] + 2 * V,
                    size_t(Cexp), size_t(Cexp), size_t(Cexp), h_v,
                    v_gdn_gate_[l], v_gdn_beta_[l], vb_z_,
                    static_cast<const float*>(lw.ssm_norm.ptr), vb_y_, vb_gdn_ctr_,
                    d_parent, h_v, h_v, Sd_l, eps, N, ps, fuse_output ? e_x : nullptr);
            } else if (!use_treewy && tree_gdn_seq) {
                for (int n = 0; n < N; ++n) {
                    const int par = spec.parent[n];
                    const float* st_in  = par < 0 ? (parity_pool_ ? gdn_state_base(l) : gdn_state_[l])
                                                  : st_stag + size_t(par) * st_elems;
                    float*       st_out = st_stag + size_t(n) * st_elems;
                    kernels::launch_gdn_step_out_norm(st_in, st_out,
                                                      v_gdn_exp_[l] + size_t(n) * Cexp,
                                                      v_gdn_exp_[l] + size_t(n) * Cexp + V,
                                                      vb_h_ + size_t(n) * gdn_width_ + 2 * qk,
                                                      vb_ggate_ + size_t(n) * h_v,
                                                      vb_beta_  + size_t(n) * h_v,
                                                      vb_z_ + size_t(n) * V,
                                                      static_cast<const float*>(lw.ssm_norm.ptr),
                                                      vb_y_ + size_t(n) * V,
                                                      h_v, h_v, Sd_l, eps, ps);
                }
            } else if (!use_treewy) {
                kernels::launch_gdn_step_out_norm_tree(
                    parity_pool_ ? gdn_state_base(l) : gdn_state_[l],
                    st_stag,
                    v_gdn_exp_[l], v_gdn_exp_[l] + V, vb_h_ + 2 * qk,
                    size_t(Cexp), size_t(Cexp), size_t(gdn_width_),
                    vb_ggate_, vb_beta_, vb_z_,
                    static_cast<const float*>(lw.ssm_norm.ptr),
                    vb_y_, d_parent, h_v, h_v, Sd_l, eps, N, ps);
            }
            if (std::getenv("UKA_TREE_ADUMP") && l == 0) {
                hipStreamSynchronize(ps);
                auto h64 = [](const float* row, int cnt) {
                    uint64_t h = 1469598103934665603ULL;
                    for (int i = 0; i < cnt; ++i) {
                        uint32_t u; std::memcpy(&u, &row[i], 4);
                        h = (h ^ u) * 1099511628211ULL;
                    }
                    return h;
                };
                std::vector<float> qb(size_t(N) * gdn_width_);
                hipMemcpy(qb.data(), v_gdn_qkv_[l], qb.size() * 4, hipMemcpyDeviceToHost);
                std::fprintf(stderr, "[GDN-QKV] l=%d ", l);
                for (int n = 0; n < N; ++n)
                    std::fprintf(stderr, "%016llx,", (unsigned long long)h64(qb.data() + size_t(n) * gdn_width_, gdn_width_));
                const size_t cve = size_t(gdn_width_) * 3;
                std::vector<float> cb(cve * N);
                hipMemcpy(cb.data(), cv_stag, cb.size() * 4, hipMemcpyDeviceToHost);
                std::fprintf(stderr, " cvstag=[");
                for (int n = 0; n < N; ++n)
                    std::fprintf(stderr, "%016llx,", (unsigned long long)h64(cb.data() + size_t(n) * cve, cve));
                std::fprintf(stderr, "]\n");
                std::vector<float> hb(size_t(N) * gdn_width_);
                hipMemcpy(hb.data(), vb_h_, hb.size() * 4, hipMemcpyDeviceToHost);
                std::fprintf(stderr, "[GDN-CV] l=%d ", l);
                for (int n = 0; n < N; ++n)
                    std::fprintf(stderr, "%016llx,", (unsigned long long)h64(hb.data() + size_t(n) * gdn_width_, gdn_width_));
                // Per-1024-channel-block hashes of node 1 — locates WHERE the
                // row differs (conv region vs expand region vs v region).
                std::fprintf(stderr, " n1blk=[");
                for (int b = 0; b < 10; ++b)
                    std::fprintf(stderr, "%016llx,", (unsigned long long)h64(hb.data() + gdn_width_ + b * 1024, 1024));
                std::fprintf(stderr, "]");
                std::vector<float> yb(size_t(N) * V);
                hipMemcpy(yb.data(), vb_y_, yb.size() * 4, hipMemcpyDeviceToHost);
                std::fprintf(stderr, " y=[");
                for (int n = 0; n < N; ++n)
                    std::fprintf(stderr, "%016llx,", (unsigned long long)h64(yb.data() + size_t(n) * V, V));
                std::vector<float> sb(st_elems * N);
                hipMemcpy(sb.data(), st_stag, sb.size() * 4, hipMemcpyDeviceToHost);
                std::fprintf(stderr, "] st=[");
                for (int n = 0; n < N; ++n)
                    std::fprintf(stderr, "%016llx,", (unsigned long long)h64(sb.data() + size_t(n) * st_elems, st_elems));
                std::fprintf(stderr, "]\n");
            }
            if (exl3_ && !fuse_output) kernels::launch_f32_to_fp16_batch(vb_y_, e_x, N * V, ps);
            if (!proj_mm(lw.ssm_out, vb_y_, e_x, vb_bout_, H, V)) return false;
        }
        kernels::launch_gr_write_batch(vb_R_, vb_bout_, vb_inj_, N, H, hc, ps);

        // Half 2: HC read -> Router -> grouped dual-GPU MoE -> HC write
        kernels::launch_rms_norm_grouped(vb_R_, static_cast<const float*>(lw.hc_ffn_norm.ptr), vb_xn_, H, N * hc, hc, eps, ps);
        dense_mm(lw.hc_ffn_down, vb_xn_, vb_lo_,      hc_lr,  hc_dim);
        kernels::launch_gr_down_silu_batch(vb_lo_, N, hc_lr, hc, ps);
        dense_mm(lw.hc_ffn_up,   vb_lo_, vb_gate_hc_, hc_dim, hc_lr);
        kernels::launch_gr_pre_gated_batch_fp16(vb_xn_, vb_gate_hc_, vb_mixed_, vb_xfp16_, N, H, hc, ps);

        dense_mm(lw.ffn_gate_inp, vb_mixed_, vb_rlogits_, n_exp, H);
        kernels::launch_router_top10_batch(vb_rlogits_, v_to_d0(vs_rids_), v_to_d0(vs_rw_),
                                           N, n_exp, k_used, ps);

        if (!exl3_) {
            // GGUF grouped experts consume the same quantized row batch as the
            // linear verify path. Stage it before ev_primary_ so the host sync
            // below also covers these tiny D2H copies.
            kernels::launch_quantize_q8_1(vb_mixed_, vb_xq8_1_, N * H, ps);
            hipMemcpyAsync(vs_x_q8_1_, vb_xq8_1_, size_t(N) * (H / 32) * sizeof(BlockQ8_1), hipMemcpyDeviceToHost, ps);
            // Keep the fp16 fallback input valid for every mixed-quantization
            // combination; the grouped fast path still uses q8_1 when eligible.
            hipMemcpyAsync(vs_x_fp16_, vb_xfp16_, size_t(N) * H * sizeof(__half), hipMemcpyDeviceToHost, ps);
        }
        // ev_primary_ covers rids/rw *and* the vb_xfp16_ rows, so after the
        // host sync below a cold-side D2H on hs may pull x directly.
        hipEventRecord(ev_primary_, ps);
        dense_mm(lw.hc_ffn_inject, vb_xn_, vb_inj_, hc, hc_dim);
        if (!proj_mm(lw.ffn_gate_shexp, vb_mixed_, vb_xfp16_, vb_sh_g_, FFN, H) || !proj_mm(lw.ffn_up_shexp, vb_mixed_, vb_xfp16_, vb_sh_u_, FFN, H)) return false;
        // The fused swiglu_fp16 is NOT bit-identical to swiglu+f32_to_fp16 in
        // practice — use the same unfused pair as the linear path.
        kernels::launch_swiglu(vb_sh_g_, vb_sh_u_, vb_sh_g_, N * FFN, ps);
        if (exl3_) kernels::launch_f32_to_fp16_batch(vb_sh_g_, e_x, N * FFN, ps);
        if (!proj_mm(lw.ffn_down_shexp, vb_sh_g_, e_x, vb_sh_out_, H, FFN)) return false;
        kernels::launch_shared_gate_scale_batch(vb_mixed_, static_cast<const float*>(lw.ffn_gate_inp_shexp.ptr), vb_sh_out_, N, H, ps);
        hipEventSynchronize(ev_primary_);

        if (!exl3_) {
            // GGUF tree MoE: same grouped Q4_K/Q6_K/IQ4_XS expert kernels and
            // hot/cold split as verify_tokens_batch, but node rows are tree nodes.
            if (n_exp > 512 || max_pairs > 160) { err = "tree verify: unsupported GGUF expert geometry"; return false; }
            int32_t gg_head[512];
            int32_t gg_active[160], gg_next[160], gg_tok[160];
            float gg_wt[160];
            std::fill_n(gg_head, n_exp, -1);
            int n_act = 0, n_pair = 0;
            for (int t = 0; t < N; ++t) {
                for (int j = 0; j < k_used; ++j) {
                    const int eid = vs_rids_[t * k_used + j];
                    const float w = vs_rw_[t * k_used + j];
                    if (eid < 0 || eid >= n_exp) continue;
                    ++expert_counts_[size_t(l) * n_exp + eid];
                    if (expert_aware_) ea_node_sets_[t].set(eid);
                    if (gg_head[eid] < 0) gg_active[n_act++] = eid;
                    gg_tok[n_pair] = t;
                    gg_wt[n_pair] = w;
                    gg_next[n_pair] = gg_head[eid];
                    gg_head[eid] = n_pair++;
                }
            }

            int n_hot_g = 0, hot_p = 0, n_cold_g = 0, cold_p = 0;
            vs_hot_meta_->hoff[0] = 0;
            vs_coff_[0] = 0;
            for (int ai = 0; ai < n_act; ++ai) {
                const int eid = gg_active[ai];
                const int slot = lw.hot_slot[eid];
                if (slot >= 0) {
                    vs_hot_meta_->hgate[n_hot_g] = static_cast<const uint8_t*>(lw.hot_gate_vram) + size_t(slot) * lw.exp_gate_stride;
                    vs_hot_meta_->hup[n_hot_g]   = static_cast<const uint8_t*>(lw.hot_up_vram)   + size_t(slot) * lw.exp_up_stride;
                    vs_hot_meta_->hdown[n_hot_g] = static_cast<const uint8_t*>(lw.hot_down_vram) + size_t(slot) * lw.exp_down_stride;
                    for (int idx = gg_head[eid]; idx >= 0; idx = gg_next[idx]) {
                        vs_hot_meta_->htok[hot_p] = gg_tok[idx];
                        vs_hot_meta_->hw[hot_p]   = gg_wt[idx];
                        ++hot_p;
                    }
                    vs_hot_meta_->hoff[++n_hot_g] = hot_p;
                } else {
                    vs_cgate_[n_cold_g] = static_cast<const uint8_t*>(lw.cold_gate_base) + size_t(eid) * lw.exp_gate_stride;
                    vs_cup_[n_cold_g]   = static_cast<const uint8_t*>(lw.cold_up_base)   + size_t(eid) * lw.exp_up_stride;
                    vs_cdown_[n_cold_g] = static_cast<const uint8_t*>(lw.cold_down_base) + size_t(eid) * lw.exp_down_stride;
                    for (int idx = gg_head[eid]; idx >= 0; idx = gg_next[idx]) {
                        vs_ctok_[cold_p] = gg_tok[idx];
                        vs_cw_[cold_p]   = gg_wt[idx];
                        ++cold_p;
                    }
                    vs_coff_[++n_cold_g] = cold_p;
                }
            }

            if (n_cold_g > 0 && !rt_.has_helper()) {
                err = "GGUF tree verify: cold experts require the helper device";
                return false;
            }
            if (n_cold_g > 0) {
                hipSetDevice(rt_.helper().id);
                hipMemsetAsync(vc_out_f32_, 0, size_t(N) * H * sizeof(float), hs);
                kernels::launch_grouped_moe_experts_t4_q8_1(
                    lw.exp_gate_type, v_to_d1(vs_cgate_),
                    lw.exp_up_type,   v_to_d1(vs_cup_),
                    lw.exp_down_type, v_to_d1(vs_cdown_),
                    v_to_d1(vs_coff_), v_to_d1(vs_ctok_), v_to_d1(vs_cw_),
                    v_to_d1(vs_x_q8_1_), v_to_d1(vs_x_fp16_), vc_inter_, vc_out_f32_,
                    n_cold_g, H, FFN, hs);
                int8_t* vs_cold_q8 = reinterpret_cast<int8_t*>(vs_cold_fp16_);
                __half* vs_cold_sc = reinterpret_cast<__half*>(vs_cold_q8 + size_t(N) * H);
                kernels::launch_f32_to_q8_32_batch(vc_out_f32_, v_to_d1(vs_cold_q8), v_to_d1(vs_cold_sc), N * H, hs);
                const uint32_t sync_seq = ++helper_sync_seq_;
                hipStreamWriteValue32(hs, dev1_ptr(s_sync_flag_), sync_seq, 0);
                hipSetDevice(rt_.primary().id);
            }
            if (n_hot_g > 0) {
                hipMemcpyAsync(vb_hot_meta_, vs_hot_meta_, sizeof(VerifyHotMeta), hipMemcpyHostToDevice, ps);
                hipMemsetAsync(vb_hot_out_, 0, size_t(N) * H * sizeof(float), ps);
                kernels::launch_grouped_moe_experts_t4_q8_1(
                    lw.exp_gate_type, vb_hot_meta_->hgate,
                    lw.exp_up_type,   vb_hot_meta_->hup,
                    lw.exp_down_type, vb_hot_meta_->hdown,
                    vb_hot_meta_->hoff, vb_hot_meta_->htok, vb_hot_meta_->hw,
                    vb_xq8_1_, vb_xfp16_, vb_hot_inter_, vb_hot_out_,
                    n_hot_g, H, FFN, ps);
                kernels::launch_add_fp32_to_fp32(vb_sh_out_, vb_hot_out_, N * H, ps);
            }
            if (n_cold_g > 0) {
                hipStreamWaitValue32(ps, dev0_ptr(s_sync_flag_), helper_sync_seq_, hipStreamWaitValueGte);
                int8_t* vs_cold_q8 = reinterpret_cast<int8_t*>(vs_cold_fp16_);
                __half* vs_cold_sc = reinterpret_cast<__half*>(vs_cold_q8 + size_t(N) * H);
                kernels::launch_q8_32_add_to_fp32(vb_sh_out_, v_to_d0(vs_cold_q8), v_to_d0(vs_cold_sc), N * H, ps);
            }
            kernels::launch_gr_write_batch(vb_R_, vb_sh_out_, vb_inj_, N, H, hc, ps);
        } else {

        int tok_khot[kMaxVerifyT], tok_kcold[kMaxVerifyT];
        int n_hot_t = 0, n_cold_t = 0;
        for (int t = 0; t < N; ++t) {
            int kh = 0, kc = 0;
            for (int j = 0; j < k_used; ++j) {
                const int eid = vs_rids_[t * k_used + j];
                const float w = vs_rw_[t * k_used + j];
                if (eid < 0 || eid >= n_exp) continue;
                ++expert_counts_[size_t(l) * n_exp + eid];
                if (expert_aware_) ea_node_sets_[t].set(eid);
                if (lw.hot_slot[eid] >= 0) {
                    sh_hot_e[t * k_used + kh] = lw.exl3_experts[eid];
                    sh_hot_w[t * k_used + kh] = w;
                    ++kh;
                } else {
                    sh_cold_e[t * k_used + kc] = lw.exl3_experts[eid];
                    sh_cold_w[t * k_used + kc] = w;
                    ++kc;
                }
            }
            tok_khot[t] = kh;
            tok_kcold[t] = kc;
            if (kh) ++n_hot_t;
            if (kc) ++n_cold_t;
        }
        if (expert_trace_fp_) {
            std::fprintf(expert_trace_fp_, "verify,%d,%d,%d,%d,%d,%d,%d,", cur_pos_, N, l, n_hot_t, n_cold_t, n_hot_t, n_cold_t);
            for (int t = 0; t < N; ++t) {
                for (int j = 0; j < k_used; ++j) {
                    const int eid = vs_rids_[t * k_used + j];
                    if (eid >= 0 && eid < n_exp)
                        std::fprintf(expert_trace_fp_, "%s%d", (t == 0 && j == 0) ? "" : ";", eid);
                }
            }
            std::fputc('\n', expert_trace_fp_);
        }

        int gh = 0, ph = 0, gc = 0, pc = 0;
        int gh_smax_gu = 0, gh_smax_dn = 0, gc_smax_gu = 0, gc_smax_dn = 0;
        if (moe_grouped) {
            int n_act = 0, n_p = 0;
            for (int t = 0; t < N; ++t) {
                for (int j = 0; j < k_used; ++j) {
                    const int eid = vs_rids_[t * k_used + j];
                    if (eid < 0 || eid >= n_exp) continue;
                    const bool hot = lw.hot_slot[eid] >= 0;
                    const int key = (eid << 5) | (hot ? 16 : 0) |
                                    split_class[hot ? tok_khot[t] : tok_kcold[t]];
                    if (b_head[key] < 0) b_active[n_act++] = key;
                    b_tok[n_p] = t;
                    b_jdx[n_p] = j;
                    b_next[n_p] = b_head[key];
                    b_head[key] = n_p++;
                }
            }
            for (int i = 0; i < N * k_used; ++i) {
                sh_ghot_tpair[i] = -1;
                sh_gcold_tpair[i] = -1;
            }
            sh_ghot_off[0] = 0;
            sh_gcold_off[0] = 0;
            for (int ai = 0; ai < n_act; ++ai) {
                const int key = b_active[ai];
                int idx = b_head[key];
                b_head[key] = -1;
                const bool hot = (key >> 4) & 1;
                const int eid = key >> 5;
                const int cnt = key & 15;
                const int sgu = gu_splits[cnt];
                const int sdn = down_splits[cnt];
                Exl3Expert* ge  = hot ? sh_hot_e       : sh_cold_e;
                int32_t* goff   = hot ? sh_ghot_off    : sh_gcold_off;
                int32_t* gtok   = hot ? sh_ghot_tok    : sh_gcold_tok;
                int32_t* ggrp   = hot ? sh_ghot_grp    : sh_gcold_grp;
                int32_t* gsgu   = hot ? sh_ghot_sgu    : sh_gcold_sgu;
                int32_t* gsdn   = hot ? sh_ghot_sdn    : sh_gcold_sdn;
                int32_t* tpair  = hot ? sh_ghot_tpair  : sh_gcold_tpair;
                int& G = hot ? gh : gc;
                int& P = hot ? ph : pc;
                while (idx >= 0) {
                    const int g = G++;
                    ge[g] = lw.exl3_experts[eid];
                    gsgu[g] = sgu;
                    gsdn[g] = sdn;
                    for (int r = 0; r < 32 && idx >= 0; ++r) {
                        const int t = b_tok[idx];
                        gtok[P] = t;
                        ggrp[P] = g;
                        tpair[t * k_used + b_jdx[idx]] = P++;
                        idx = b_next[idx];
                    }
                    goff[G] = P;
                }
                if (hot) {
                    gh_smax_gu = std::max(gh_smax_gu, sgu);
                    gh_smax_dn = std::max(gh_smax_dn, sdn);
                } else {
                    gc_smax_gu = std::max(gc_smax_gu, sgu);
                    gc_smax_dn = std::max(gc_smax_dn, sdn);
                }
            }
        }
        if (n_cold_t > 0) {
            if (!rt_.has_helper()) { err = "EXL3 cold experts require the 8060S helper"; return false; }
            hipSetDevice(rt_.helper().id);
            // x rows are consumed only by the dev1 cold stages; the copy runs
            // here (rarely) instead of unconditionally on the primary stream.
            // ev_primary_ already fired, so vb_xfp16_ is settled and visible.
            hipMemcpy(sh_x_fp16, vb_xfp16_, size_t(N) * H * sizeof(__half), hipMemcpyDeviceToHost);
            if (moe_grouped) {
                auto cscratch = reinterpret_cast<_Float16*>(vc_inter_);
                hipError_t st = launch_exl3_moe_grouped_gate_up_swiglu(
                    to_d1(sh_cold_e), to_d1(sh_gcold_off), to_d1(sh_gcold_tok),
                    to_d1(sh_gcold_grp), to_d1(sh_gcold_sgu), gc, pc, gc_smax_gu,
                    FFN, reinterpret_cast<const _Float16*>(to_d1(sh_x_fp16)),
                    cscratch, hs, N);
                if (st == hipSuccess)
                    st = launch_exl3_moe_grouped_down_weighted(
                        to_d1(sh_cold_e), to_d1(sh_gcold_off), to_d1(sh_gcold_grp),
                        to_d1(sh_gcold_sdn), gc, pc, gc_smax_dn, H, cscratch,
                        to_d1(sh_gcold_tpair), v_to_d1(vs_rw_), N, k_used,
                        to_d1(sh_cold_out), hs);
                if (!exl3_status(st, err)) { hipSetDevice(rt_.primary().id); return false; }
            } else {
                auto cscratch = reinterpret_cast<_Float16*>(h8060_inter_);
                for (int t = 0; t < N; ++t) {
                    if (!tok_kcold[t]) continue;
                    hipError_t st = launch_exl3_moe_gate_up_swiglu(
                        to_d1(sh_cold_e + t * k_used), tok_kcold[t], FFN,
                        reinterpret_cast<const _Float16*>(to_d1(sh_x_fp16) + size_t(t) * H), cscratch, hs);
                    if (st == hipSuccess)
                        st = launch_exl3_moe_down_weighted(
                            to_d1(sh_cold_e + t * k_used), tok_kcold[t], H, cscratch,
                            to_d1(sh_cold_w + t * k_used), to_d1(sh_cold_out) + size_t(t) * H, hs);
                    if (!exl3_status(st, err)) { hipSetDevice(rt_.primary().id); return false; }
                }
            }
            hipSetDevice(rt_.primary().id);
        }

        if (n_hot_t > 0) {
            if (moe_grouped) {
                auto hscratch = reinterpret_cast<_Float16*>(vb_hot_inter_);
                hipError_t st = launch_exl3_moe_grouped_gate_up_swiglu(
                    to_d0(sh_hot_e), to_d0(sh_ghot_off), to_d0(sh_ghot_tok),
                    to_d0(sh_ghot_grp), to_d0(sh_ghot_sgu), gh, ph, gh_smax_gu,
                    FFN, reinterpret_cast<const _Float16*>(vb_xfp16_),
                    hscratch, ps, N);
                if (st == hipSuccess)
                    st = launch_exl3_moe_grouped_down_weighted(
                        to_d0(sh_hot_e), to_d0(sh_ghot_off), to_d0(sh_ghot_grp),
                        to_d0(sh_ghot_sdn), gh, ph, gh_smax_dn, H, hscratch,
                        to_d0(sh_ghot_tpair), v_to_d0(vs_rw_), N, k_used,
                        vb_hot_out_, ps);
                if (!exl3_status(st, err)) return false;
            } else {
                auto hscratch = reinterpret_cast<_Float16*>(d_hot_inter_);
                for (int t = 0; t < N; ++t) {
                    if (!tok_khot[t]) continue;
                    hipError_t st = launch_exl3_moe_gate_up_swiglu(
                        to_d0(sh_hot_e + t * k_used), tok_khot[t], FFN,
                        reinterpret_cast<const _Float16*>(vb_xfp16_ + size_t(t) * H), hscratch, ps);
                    if (st == hipSuccess)
                        st = launch_exl3_moe_down_weighted(
                            to_d0(sh_hot_e + t * k_used), tok_khot[t], H, hscratch,
                            to_d0(sh_hot_w + t * k_used), vb_hot_out_ + size_t(t) * H, ps);
                    if (!exl3_status(st, err)) return false;
                }
            }
        }

        if (n_cold_t > 0) hipStreamSynchronize(hs);

        // Shared-expert + inject results must land before the combine.
        if (n_hot_t > 0)
            kernels::launch_f32_to_fp16_batch(vb_hot_out_, hot16, N * H, ps);
        if (n_cold_t > 0)
            kernels::launch_f32_to_fp16_batch(to_d0(sh_cold_out), cold16, N * H, ps);
        for (int t = 0; t < N; ++t)
            sh_flags[t] = (tok_khot[t] > 0 ? 1 : 0) | (tok_kcold[t] > 0 ? 2 : 0);
        kernels::launch_moe_combine_and_gr_write_batch(vb_sh_out_, hot16, cold16,
                                                       to_d0(sh_flags), vb_inj_, vb_R_, N, H, hc, ps);
        }
        dbg_dump_r("tree", l, "ffn", vb_R_, N, hc_dim, ps);
        if (dflash2_.is_loaded() ||
            (dfly2_ckpt_.loaded && dfly2_ckpt_.cfg.has_tap_fusion)) {
            const int dslot = dflash2_.tap_slot_for_layer(l);
            if (dslot >= 0) {
                kernels::launch_dflash2_stream_mean(vb_R_, v_dflash_cap_, N, H, dslot, spec_tap_count(), ps);
            }
        }
    }

    // Final HC collapse -> LM Head -> per-node argmax.
    hipMemcpyAsync(v_R_out_, vb_R_, size_t(N) * hc_dim * sizeof(float), hipMemcpyDeviceToDevice, ps);
    const int vocab = static_cast<int>(tok_.vocab_size());
    kernels::launch_rms_norm_grouped(vb_R_, static_cast<const float*>(w_out_hc_norm_.ptr), vb_xn_, H, N * hc, hc, eps, ps);
    dense_mm(w_out_hc_down_, vb_xn_, vb_lo_,     hc_lr,  hc_dim);
    kernels::launch_gr_down_silu_batch(vb_lo_, N, hc_lr, hc, ps);
    dense_mm(w_out_hc_up_,   vb_lo_, vb_gate_hc_, hc_dim, hc_lr);
    if (exl3_) {
        kernels::launch_gr_pre_gated_batch_fp16(vb_xn_, vb_gate_hc_, vb_mixed_, e_x, N, H, hc, ps);
    } else {
        kernels::launch_gr_pre_gated_batch(vb_xn_, vb_gate_hc_, vb_mixed_, N, H, hc, ps);
    }
    bool fused_ok = false;
    if (exl3_) {
        if (lmhead_verify_fused()) {
            hist_flush(ps);
            fused_ok = true;
            for (int off = 0; off < N; off += 8) {
                const int mm = std::min(8, N - off);
                hipError_t st = launch_exl3_lmhead_argmax(
                    w_output_.matrix,
                    reinterpret_cast<const _Float16*>(e_x + size_t(off) * H), mm,
                    d_ban_mask_, ban_penalty_,
                    (sampling_.repeat_penalty > 1.0f) ? d_tok_hist_ : nullptr,
                    sampling_.repeat_penalty, v_to_d0(vs_preds_) + off, ps);
                if (st == hipErrorNotSupported) { fused_ok = false; break; }
                if (!exl3_status(st, err)) return false;
            }
        }
        if (!fused_ok) {
            for (int off = 0; off < N; off += 8) {
                const int mm = std::min(8, N - off);
                hipError_t st = launch_exl3_gemv_f16(w_output_.matrix,
                                                     reinterpret_cast<const _Float16*>(e_x + size_t(off) * H),
                                                     v_logits_ + size_t(off) * vocab,
                                                     reinterpret_cast<_Float16*>(e_xr), mm, ps);
                if (!exl3_status(st, err)) return false;
            }
            kernels::launch_argmax_f32_batch(v_logits_, N, vocab, v_to_d0(vs_preds_), ps, d_ban_mask_, ban_penalty_);
        }
    } else {
        if (lmhead_verify_fused()) {
            hist_flush(ps);
            fused_ok = kernels::launch_lmhead_argmax(
                w_output_.type, w_output_.ptr, vb_mixed_, N, vocab, H,
                d_ban_mask_, ban_penalty_,
                (sampling_.repeat_penalty > 1.0f) ? d_tok_hist_ : nullptr,
                sampling_.repeat_penalty, v_to_d0(vs_preds_), ps);
        }
        if (!fused_ok) {
            kernels::launch_gemm(w_output_.type, w_output_.ptr, vb_mixed_, v_logits_, N, vocab, H, ps);
            kernels::launch_argmax_f32_batch(v_logits_, N, vocab, v_to_d0(vs_preds_), ps, d_ban_mask_, ban_penalty_);
        }
    }
    last_verify_fused_ = fused_ok;
    spin_wait(ps, ev_primary_);

    out_preds.resize(N);
    for (int i = 0; i < N; ++i) out_preds[i] = vs_preds_[i];
    if (expert_aware_) expert_refresh_step_union(N);
    if (std::getenv("UKA_TREE_DUMP")) {
        std::fprintf(stderr, "[TREE] pos=%d N=%d par=[", spec.base_pos, N);
        for (int i = 0; i < N; ++i) std::fprintf(stderr, "%d,", spec.parent[i]);
        std::fprintf(stderr, "] dep=[");
        for (int i = 0; i < N; ++i) std::fprintf(stderr, "%d,", spec.depth[i]);
        std::fprintf(stderr, "] toks=[");
        for (int i = 0; i < N; ++i) std::fprintf(stderr, "%d,", spec.tokens[i]);
        std::fprintf(stderr, "] preds=[");
        for (int i = 0; i < N; ++i) std::fprintf(stderr, "%d,", out_preds[i]);
        std::fprintf(stderr, "]\n");
    }
    return true;
}

// Replay the accepted path (spec.path_indices[0..n_keep-1], root first) into
// every committed structure. All writes are exact-replay kernels that consume
// the tentative values computed by verify_tree_exl3.
void UkaEngine::commit_tree_state(const TreeSpec& spec, int n_keep, int pos0, hipStream_t ps) {
    const auto& cfg = model_.config();
    const int hc_dim   = static_cast<int>(cfg.embedding_length) * static_cast<int>(cfg.hc_count);
    const int n_layers = static_cast<int>(cfg.block_count);
    const int h_v      = static_cast<int>(cfg.ssm_time_step_rank);
    const int n_kv     = static_cast<int>(cfg.head_count_kv);
    const int hd       = static_cast<int>(cfg.key_length);
    const float eps    = cfg.rms_eps;

    const bool pooled = parity_pool_ && gdn_commit_stream_;
    hipStream_t cs = ps;
    if (pooled) {
        cs = gdn_commit_stream_;
        hipEventRecord(ev_gdn_pre_, ps);
        hipStreamWaitEvent(cs, ev_gdn_pre_, 0);
    }

    if (ple_hist_dev_) {
        kernels::launch_tree_ple_commit(spec, n_keep, v_ple_norm_, ple_hist_dev_,
                                        nullptr, hc_dim, cs);
    }
    for (int r = 0; r < n_keep; ++r) {
        ple_prev_[0] = ple_prev_[1];
        ple_prev_[1] = spec.tokens[spec.path_indices[r]];
    }

    // Commit positions pos0+r for the accepted path (reused by QSA re-append).
    // vs_commit_pos_ is commit-private: vs_posids_ is rewritten by the next
    // step's verify on the host while this commit's kernels may still be in
    // flight on cs. The event sync guarantees the previous commit's kernels
    // finished reading the buffer before we overwrite it.
    if (pooled) hipEventSynchronize(ev_gdn_commit_);
    for (int r = 0; r < n_keep; ++r) vs_commit_pos_[r] = pos0 + r;
    const int32_t* d_posids = reinterpret_cast<const int32_t*>(
        static_cast<uint8_t*>(vs_d0_) + (reinterpret_cast<uintptr_t>(vs_commit_pos_) -
                                         reinterpret_cast<uintptr_t>(v_shared_.host_ptr)));

    for (int l = 0; l < n_layers; ++l) {
        const auto& lw = layers_[l];
        if (lw.is_qsa) {
            // Re-append the accepted nodes' raw KV into the committed ring at
            // pos0+r — the append kernel is deterministic, so the committed
            // values are bit-identical to what the linear path would write.
            for (int r = 0; r < n_keep; ++r) {
                const int node = spec.path_indices[r];
                const size_t o_kv = size_t(node) * n_kv * hd;
                if (kv_int8_) {
                    kernels::launch_qsa_k_norm_rope_append_q8(v_qsa_rk_[l] + o_kv, v_qsa_rv_[l] + o_kv,
                                                              static_cast<const float*>(lw.attn_k_norm.ptr),
                                                              k_cache_q8_[l], k_scale_q8_[l],
                                                              v_cache_q8_[l], v_scale_q8_[l],
                                                              n_kv, hd, static_cast<int>(cfg.rope_dim),
                                                              d_posids + r, max_seq_, cfg.rope_freq_base, eps, cs);
                    if (decode_index_enabled_ && lw.has_indexer && idx_k_cache_[l] && v_idx_qk_[l]) {
                        const size_t idx_row = size_t(node) * (cfg.indexer_head_count + 1) * cfg.indexer_key_length;
                        kernels::launch_qsa_decode_pool_key(
                            v_idx_qk_[l] + idx_row + size_t(cfg.indexer_head_count) * cfg.indexer_key_length,
                            static_cast<const float*>(lw.idx_k_norm.ptr), idx_k_cache_[l],
                            d_posids + r, static_cast<int>(cfg.rope_dim), cfg.rope_freq_base, eps, cs);
                    }
                } else {
                    kernels::launch_qsa_k_norm_rope_append(v_qsa_rk_[l] + o_kv, v_qsa_rv_[l] + o_kv,
                                                           static_cast<const float*>(lw.attn_k_norm.ptr),
                                                           k_cache_[l], v_cache_[l],
                                                           n_kv, hd, static_cast<int>(cfg.rope_dim),
                                                           d_posids + r, max_seq_, cfg.rope_freq_base, eps, cs);
                }
            }
        } else {
            // Replay the accepted path with the same sequential kernels from
            // the persisted per-layer inputs — bit-identical to the staged
            // states, so no per-layer staging is needed.
            const int Sd  = static_cast<int>(cfg.ssm_state_size);
            const int h_k = static_cast<int>(cfg.ssm_group_count);
            const size_t Cexp = size_t(3) * Sd * h_v;
            const float* st_in;  float* st_out;
            const float* cv_in;  float* cv_out;
            if (pooled) {
                st_in  = gdn_state_base(l); st_out = gdn_state_stag(l);
                cv_in  = gdn_conv_base(l);  cv_out = gdn_conv_stag(l);
            } else {
                st_in = st_out = gdn_state_[l];
                cv_in = cv_out = gdn_conv_state_[l];
            }
            const bool use_treewy = !exl3_ && Sd == 128 && (h_v == 32 || h_v == 48) &&
                                    gdn_width_ == (2 * h_k + h_v) * Sd;
            if (use_treewy) {
                // TreeWy retains the packed rows, innovations, and triangular
                // coefficients for every layer. One closed-form commit installs
                // the whole accepted root->terminal path; unlike the EXL3 replay
                // this does not recompute each node's full recurrent state.
                const int terminal = spec.path_indices[n_keep - 1];
                const int V = h_v * Sd;
                const float* packed = v_gdn_h_[l];
                const float* tw_u = v_gdn_exp_[l];
                const float* tw_scratch = tw_u + size_t(spec.n_nodes) * V;
                if (pooled) {
                    kernels::launch_treewy_commit_conv_ooc(spec, terminal, cv_in, cv_out,
                                                           v_gdn_qkv_[l], cs, h_v);
                    kernels::launch_treewy_gdn_commit_state_ooc(spec, terminal, packed, tw_scratch, tw_u,
                                                                st_in, st_out, cs, h_v);
                } else {
                    kernels::launch_treewy_commit_conv(spec, terminal, cv_out,
                                                       v_gdn_qkv_[l], cs, h_v);
                    kernels::launch_treewy_gdn_commit_state(spec, terminal, packed, tw_scratch, tw_u,
                                                            st_out, cs, h_v);
                }
            } else {
                for (int r = 0; r < n_keep; ++r) {
                    const int node = spec.path_indices[r];
                    kernels::launch_gdn_conv_silu_l2(r ? cv_out : cv_in, cv_out,
                                                     v_gdn_qkv_[l] + size_t(node) * gdn_width_,
                                                     static_cast<const float*>(lw.ssm_conv1d.ptr),
                                                     vb_h_, gdn_width_, h_k, Sd, eps, cs);
                    kernels::launch_gdn_step_out_norm(r ? st_out : st_in, st_out,
                                                      v_gdn_exp_[l] + size_t(node) * Cexp,
                                                      v_gdn_exp_[l] + size_t(node) * Cexp + size_t(Sd) * h_v,
                                                      v_gdn_exp_[l] + size_t(node) * Cexp + size_t(2) * Sd * h_v,
                                                      v_gdn_gate_[l] + size_t(node) * h_v,
                                                      v_gdn_beta_[l] + size_t(node) * h_v,
                                                      vb_z_, static_cast<const float*>(lw.ssm_norm.ptr),
                                                      vb_y_, h_v, h_v, Sd, eps, cs);
                }
            }
        }
    }

    if (pooled) {
        hipEventRecord(ev_gdn_commit_, cs);
        // The staging slot now holds the committed state: flip so the next
        // verify/decode sees it as the new base.
        gdn_parity_ ^= 1;
    }
    cur_pos_ = pos0 + n_keep;
}

bool UkaEngine::calibrate_tree_evict(const std::vector<int32_t>& context, std::string& err) {
    const auto set = tree_evict_set();
    const auto budgets = tree_evict_verify_nodes(set);
    const int draft_depth = std::min(budgets.back() - 1, dflash2_.max_draft_tokens());
    const bool short_grid = context.size() == 8192;
    const bool long_grid = set == TreeEvictSet::Compact &&
        (context.size() == 16384 || context.size() == 32768 ||
         context.size() == 65536 || context.size() == 131072);
    if (!tree_spec_ || tree_evict_ || use_host_sampling() || expert_aware_ ||
        (!short_grid && !long_grid) || context.size() + budgets.back() > size_t(max_seq_) ||
        cur_pos_ != 0) {
        err = "Tree calibration requires fresh fixed greedy EXL3 tree mode and an 8K context "
              "(or 16K, 32K, 64K, 128K in compact mode), with room for one verification round";
        return false;
    }
    hipSetDevice(rt_.primary().id);
    const auto stream = rt_.primary_stream();
    if (!ensure_tree_scratch(err) || !dflash2_.pre_capture_per_N(context.front(), stream, err, budgets,
                                  set != TreeEvictSet::Legacy)) return false;

    static_assert(kTreeEvictWideNodes.back() <= kMaxVerifyT &&
                  kTreeEvictWideNodes.back() <= DFlash2Drafter::kMaxBlockRows);
    auto params = dfork_.params();
    DForkTreeBuilder builder(params);
    std::vector<int32_t> predictions;
    using Clock = std::chrono::steady_clock;
    auto ms = [](auto elapsed) { return std::chrono::duration<double, std::milli>(elapsed).count(); };

    const int context_end = static_cast<int>(context.size());
    int previous = 0;
    for (int ctx = short_grid ? 0 : 16384; ctx <= context_end;
         ctx = short_grid ? ctx + 1024 : ctx * 2) {
        int32_t anchor = context.front();
        if (ctx != 0) {
            const std::vector<int32_t> chunk(context.begin() + previous, context.begin() + ctx);
            if (!prefill_tokens(chunk, anchor, err)) return false;
            previous = ctx;
        }
        for (int trial = 0; trial < 25; ++trial) {
            for (size_t j = 0; j < budgets.size(); ++j) {
                const int nodes = budgets[(trial + j) % budgets.size()];
                int32_t tokens[kMaxVerifyT - 1][kMaxBranch];
                float probs[kMaxVerifyT - 1][kMaxBranch];
                const auto start = Clock::now();
                if (!dflash2_.draft_marginals(draft_depth, ctx, anchor, &tokens[0][0], &probs[0][0], stream, err))
                    return false;
                DForkCands cands[kMaxVerifyT - 1];
                const int depth_limit = std::min(nodes - 1, draft_depth);
                for (int d = 0; d < depth_limit; ++d) {
                    cands[d].n = kMaxBranch;
                    std::copy_n(tokens[d], kMaxBranch, cands[d].toks);
                    std::copy_n(probs[d], kMaxBranch, cands[d].probs);
                }
                builder.params_mut().max_nodes = nodes - 1;
                TreeSpec spec;
                builder.build(anchor, ctx, cands, depth_limit, spec);
                if (spec.n_nodes != nodes) { err = "Tree calibration did not fill the node budget"; return false; }
                const auto before_verify = Clock::now();
                if (!verify_tree_exl3(spec, predictions, err)) return false;
                const auto end = Clock::now();
                if (trial >= 5)
                    std::printf("TREE_CALIB %d %d %.6f %.6f\n", ctx, nodes,
                                ms(end - before_verify), ms(end - start));
            }
        }
        std::fflush(stdout);
    }
    return true;
}

bool UkaEngine::speculative_step_tree(int32_t cur_tok, std::vector<int32_t>& out_tokens,
                                      int& out_n_draft, int& out_n_acc, std::string& err) {
    out_tokens.clear();
    out_n_draft = 0;
    out_n_acc = 0;
    const int pos0  = cur_pos_;
    const int avail = max_seq_ - cur_pos_;
    hipSetDevice(rt_.primary().id);
    hipStream_t ps = rt_.primary_stream();

    const bool prof = (std::getenv("UKA_PROF") != nullptr);
    auto now_ms = []() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double t0 = prof ? now_ms() : 0.0;

    const bool decode_order = use_gguf_decode_order() && !expert_aware_;
    if (!decode_order && !ensure_tree_scratch(err)) return false;

    const auto evict_nodes = tree_evict_nodes(tree_evict_set_);
    int draft_nodes = tree_nodes_;
    if (tree_evict_) {
        const auto end = std::upper_bound(evict_nodes.begin(), evict_nodes.end(), avail);
        draft_nodes = end == evict_nodes.begin() ? 1 : *(end - 1);
    }
    const int limit = std::min({draft_nodes - 1, dflash2_.max_draft_tokens(), avail - 1});
    if (limit < 1) {
        int32_t next = 0;
        if (!forward_token(cur_tok, next, err)) return false;
        out_tokens.push_back(next);
        return true;
    }

    const bool sequoia_on = sequoia_tree_requested();
    const bool selector = !sequoia_on && dfork_.params().selector_gamma > 0.0;
    const float* selector_edges = nullptr;
    // 1. One DFlash2 block-diffusion forward -> per-position TRUE marginals.
    int32_t cand_toks[kMaxVerifyT - 1][kMaxBranch];
    float   cand_probs[kMaxVerifyT - 1][kMaxBranch];
    // The root is always verified. Run it while the drafter reads the prior
    // context, and publish the root tap only after that read completes.
    const bool overlap_requested = decode_order && !tree_evict_ && !prof && d_dflash_cap_ &&
        !std::getenv("UKA_TARGETROWS");
    if (overlap_requested && !tree_draft_stream_) {
        hipStreamCreateWithFlags(&tree_draft_stream_, hipStreamNonBlocking);
    }
    const bool overlap_root = overlap_requested && tree_draft_stream_;
    int32_t root_prediction = 0;
    if (overlap_root) {
        if (!exl3_status(hipEventRecord(ev_primary_, ps), err) ||
            !exl3_status(hipStreamWaitEvent(tree_draft_stream_, ev_primary_, 0), err)) return false;
        if (!dflash2_.begin_draft_marginals(limit, pos0, cur_tok, tree_draft_stream_, err)) return false;
        const bool root_ok = forward_token_impl(cur_tok, root_prediction, err, false, false);
        std::string draft_err;
        const bool draft_ok = dflash2_.finish_draft_marginals(
            limit, &cand_toks[0][0], &cand_probs[0][0], draft_err, selector ? &selector_edges : nullptr);
        if (!root_ok) return false;
        if (!draft_ok) { err = std::move(draft_err); return false; }
        if (!dflash2_.commit_context(d_dflash_cap_, 1, pos0, ps, err)) return false;
    } else if (!dflash2_.draft_marginals(limit, pos0, cur_tok, &cand_toks[0][0],
                                        &cand_probs[0][0], ps, err,
                                        selector ? &selector_edges : nullptr)) {
        return false;
    }
    double t1 = prof ? now_ms() : 0.0;

    // 2. DForkTree build (beam expand + global top-B ancestor-closed select).
    DForkCands cands[kMaxVerifyT - 1];
    for (int k = 0; k < limit; ++k) {
        cands[k].n = kMaxBranch;
        std::memcpy(cands[k].toks,  cand_toks[k],  kMaxBranch * sizeof(int32_t));
        std::memcpy(cands[k].probs, cand_probs[k], kMaxBranch * sizeof(float));
        if (selector)
            cands[k].selector_edges = selector_edges + k * kMaxBranch * kMaxBranch;
    }
    // Expert-aware: predict each candidate's expert footprint (token -> last
    // observed set; unseen tokens get the conservative global union) and seed
    // the root union with experts already touched recently.
    ExpertSet ea_sets[kMaxVerifyT - 1][kMaxBranch];
    if (expert_aware_) {
        ExpertSet& base = dfork_.expert_base_union();
        base = expert_tracker_.recent_union();
        base.or_inplace(expert_step_union_);
        for (int k = 0; k < limit; ++k) {
            for (int j = 0; j < kMaxBranch; ++j) {
                const auto it = tok_experts_.find(cands[k].toks[j]);
                ea_sets[k][j] = it != tok_experts_.end() ? it->second : expert_global_;
            }
            cands[k].experts = ea_sets[k];
        }
    }
    // UKA_TARGETROWS=1: rerank the depth-1 (first-branch) candidates with the
    // retained target row for this exact root address (committed context +
    // anchor). No exact-address row -> candidates untouched (bit-identical).
    const bool tr_on = (std::getenv("UKA_TARGETROWS") != nullptr);
    const bool uni_on = (std::getenv("UKA_UNISPEC") != nullptr);
    if (tr_on) {
        const int32_t tn = static_cast<int32_t>(
            std::min<size_t>(cached_tokens_.size(), kTargetCtxTail));
        target_rows_.rerank_depth1(cached_tokens_.data() + cached_tokens_.size() - tn,
                                   tn, cur_tok, cands[0].toks, cands[0].probs, cands[0].n);
    }
    TreeSpec spec;
    SequoiaTreeBuilder sequoia;
    int selected_nodes = 0;
    if (tree_evict_) {
        const auto choice = tree_evict_select(cur_tok, pos0, draft_nodes, cands, dfork_,
                                              sequoia_on, tree_evict_set_, selector);
        spec = choice.spec;
        selected_nodes = choice.nodes;
        tree_last_nodes_ = choice.nodes;
    } else if (sequoia_on) {
        sequoia.params_mut().max_nodes = dfork_.params().max_nodes;
        sequoia.build(cur_tok, pos0, cands, limit, spec);
    } else {
        dfork_.build(cur_tok, pos0, cands, limit, spec);
    }

    if (tree_evict_ && selected_nodes == 1) {
        int32_t next = 0;
        if (!forward_token(cur_tok, next, err, true)) return false;
        out_tokens.push_back(next);
        dfork_.pmi().add_tokens(&cur_tok, 1);
        if (uni_on) {
            unispec_.note_committed(&cur_tok, 1);
            unispec_.note_round(0, 0);
        }
        if (expert_aware_) expert_step_union_.clear();
        tr_pending_row_.n = 0;
        return true;
    }

    // The GGUF correctness path evaluates only the reachable greedy branch.
    // Decode advances the canonical state as each node is checked. In the
    // batched path every node has a prediction before the accepted path commits.
    std::vector<int32_t> preds;
    if (!decode_order && !verify_tree_exl3(spec, preds, err)) return false;

    // Descend to the child whose token matches the target's prediction.
    int32_t path[kMaxTreeNodes];
    int32_t path_toks[kMaxTreeNodes];
    int n_keep = 0;
    int node = 0;
    path[n_keep++] = 0;
    int32_t prediction = 0;
    for (;;) {
        if (decode_order) {
            if (overlap_root && node == 0) {
                prediction = root_prediction;
            } else if (!forward_token(spec.tokens[node], prediction, err)) {
                return false;
            }
        } else {
            prediction = preds[node];
        }
        int next = -1;
        for (int c = 1; c < spec.n_nodes; ++c)
            if (spec.parent[c] == node && spec.tokens[c] == prediction) { next = c; break; }
        if (next < 0) break;
        path[n_keep++] = next;
        node = next;
    }
    double t2 = 0.0;
    if (prof) { hipStreamSynchronize(ps); t2 = now_ms(); }
    for (int r = 0; r < n_keep; ++r) path_toks[r] = spec.tokens[path[r]];
    // Off-spine accounting: once the greedy walk descends to any child that
    // is not the first-listed child of its parent, every later accepted token
    // lives on a branch a first-child chain could never have proposed.
    {
        bool off = false;
        for (int r = 1; r < n_keep; ++r) {
            int fc = -1;
            for (int c = 1; c < spec.n_nodes; ++c)
                if (spec.parent[c] == path[r - 1]) { fc = c; break; }
            if (path[r] != fc) off = true;
            if (off) ++tree_offspine_acc_;
        }
    }
    for (int r = 1; r < n_keep; ++r) out_tokens.push_back(path_toks[r]);
    out_tokens.push_back(prediction); // bonus token at the terminal node

    if (!decode_order) {
        std::memcpy(spec.path_indices, path, size_t(n_keep) * sizeof(int32_t));
        commit_tree_state(spec, n_keep, pos0, ps);
        const size_t hist_base = cached_tokens_.size();
        cached_tokens_.insert(cached_tokens_.end(), path_toks, path_toks + n_keep);
        hist_note_appended(hist_base, n_keep);
        if (suffix_drafter_) suffix_drafter_->append_tokens(path_toks, n_keep);
    }
    dfork_.pmi().add_tokens(path_toks, n_keep);
    if (uni_on) {
        unispec_.note_committed(path_toks, n_keep);
        unispec_.note_round(n_keep - 1, spec.n_nodes - 1);
    }
    // UKA_TARGETROWS: retain the target top-K row captured at the next root
    // address (committed context + bonus). tr_pending_row_ is filled by the
    // top-K capture path; until one produces a row this stays a no-op and the
    // depth-1 rerank above never fires.
    if (tr_on && tr_pending_row_.n > 0) {
        const int32_t tn = static_cast<int32_t>(
            std::min<size_t>(cached_tokens_.size(), kTargetCtxTail));
        target_rows_.record(cached_tokens_.data() + cached_tokens_.size() - tn, tn,
                            out_tokens.back(), tr_pending_row_.toks,
                            tr_pending_row_.probs, tr_pending_row_.n);
    }
    tr_pending_row_.n = 0; // consumed or stale: never carried across rounds
    // Feed the accepted nodes' observed footprints (rows = tree node indices)
    // back into the routing tracker + token predictor.
    if (expert_aware_) expert_note_accepted_idx(path, path_toks, n_keep);

    if (!decode_order) {
        // 6. Gather the accepted path's captured hidden states (path order) and
        //    feed the DFlash2 context ring.
        for (int r = 0; r < n_keep; ++r) vs_path_[r] = path[r];
        const auto path_dev = reinterpret_cast<const int32_t*>(
            static_cast<uint8_t*>(vs_d0_) + (reinterpret_cast<uintptr_t>(vs_path_) -
                                             reinterpret_cast<uintptr_t>(v_shared_.host_ptr)));
        kernels::launch_dflash2_gather(v_dflash_cap_, path_dev, n_keep,
                                       spec_tap_width(static_cast<int>(model_.config().embedding_length)),
                                       v_tree_gather_, ps);
        if (!dflash2_.commit_context(v_tree_gather_, n_keep, pos0, ps, err)) return false;
        if (d_dflash_cap_) {
            const size_t row_elems = size_t(spec_tap_width(static_cast<int>(model_.config().embedding_length)));
            hipMemcpyAsync(d_dflash_cap_, v_tree_gather_ + size_t(n_keep - 1) * row_elems,
                           row_elems * sizeof(float), hipMemcpyDeviceToDevice, ps);
        }
    }

    if (prof) {
        hipStreamSynchronize(ps);
        const double t3 = now_ms();
        static int ts_step_cnt = 0;
        if (++ts_step_cnt <= 8) {
            std::fprintf(stderr, "\n[uka-tree-prof step=%d nodes=%d acc=%d/%d] draft=%.2fms | verify=%.2f | commit=%.2f\n",
                         ts_step_cnt, spec.n_nodes, n_keep - 1, spec.n_nodes - 1, t1 - t0, t2 - t1, t3 - t2);
            std::fflush(stderr);
        }
    }

    out_n_draft = spec.n_nodes - 1;
    out_n_acc   = n_keep - 1;
    return true;
}

bool UkaEngine::enable_suffix_draft(std::string& err) {
    if (suffix_drafter_) return true;
    if (!init_verify_scratch(kSuffixDraftLimit + 1, err)) return false;
    suffix_drafter_ = std::make_unique<SuffixDrafter>();
    suffix_drafter_->append_tokens(cached_tokens_.data(), cached_tokens_.size());
    // The fused-verify predicate depends on suffix_drafter_ — recapture any
    // graphs baked while it was still null.
    rebuild_lm_graphs();
    return true;
}

bool UkaEngine::speculative_step(int32_t cur_tok, std::vector<int32_t>& out_tokens, int& out_n_draft, int& out_n_acc, std::string& err) {
    out_tokens.clear();
    out_n_draft = 0;
    out_n_acc = 0;
    auto decode_one = [&]() {
        int32_t next = 0;
        if (!forward_token(cur_tok, next, err)) return false;
        out_tokens.push_back(next);
        return true;
    };
    const int avail = max_seq_ - cur_pos_;
    if (!has_speculator() || !verify_ready_ || avail <= 1) return decode_one();

    // DForkTree speculative path (DFlash2, greedy fused-argmax only). EXL3 uses
    // Trellis expert/LM kernels; GGUF uses the quantized dense/grouped-MoE path.
    if (tree_spec_ && dflash2_.is_loaded() && !use_host_sampling()) {
        return speculative_step_tree(cur_tok, out_tokens, out_n_draft, out_n_acc, err);
    }

    // DFly2 host-reference drafter (--dfly2): block-parallel student over the
    // paired QSA12 KV/Index Share. Only when no GPU drafter is loaded — the
    // D2H staging makes this the correctness path, not the fast path.
    if (dfly2_ckpt_.loaded && !dflash2_.is_loaded() && !mtp_.is_loaded()) {
        return speculative_step_dfly2(cur_tok, out_tokens, out_n_draft, out_n_acc, err);
    }

    const int pos0 = cur_pos_;
    const int H = static_cast<int>(model_.config().embedding_length);
    const int hc = static_cast<int>(model_.config().hc_count);
    const int hc_dim = H * hc;

    hipSetDevice(rt_.primary().id);
    hipStream_t ps = rt_.primary_stream();

    const bool prof = (std::getenv("UKA_PROF") != nullptr);
    auto now_ms = []() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double t0 = prof ? now_ms() : 0.0;

    if (dflash2_.is_loaded() || (suffix_drafter_ && !mtp_.is_loaded())) {
        // BanditSpec online (drafter, draft_len) controller (UKA_BANDIT_SPEC=0
        // restores the fixed heuristic policy below).
        const char* bandit_env = std::getenv("UKA_BANDIT_SPEC");
        const bool bandit_on = !bandit_env || bandit_env[0] != '0';
        const bool uni_on = (std::getenv("UKA_UNISPEC") != nullptr);

        DraftResult proposal;
        if (suffix_drafter_) {
            // cur_tok is the pending target prediction, just beyond the cached prefix.
            std::array<int32_t, 32> recent;
            const size_t n = std::min(cached_tokens_.size(), recent.size() - 1);
            std::copy_n(cached_tokens_.end() - n, n, recent.begin());
            recent[n] = cur_tok;
            proposal = suffix_drafter_->speculate(recent.data(), n + 1, std::min(kSuffixDraftLimit, avail - 1));
        }

        BanditSpecController::Arm barm{BanditSpecController::Drafter::None, 0};
        const double bt0 = bandit_on ? now_ms() : 0.0;
        if (bandit_on) {
            barm = bandit_spec_.select(!proposal.tokens.empty(),
                                       static_cast<int>(proposal.tokens.size()),
                                       dflash2_.is_loaded());
            if (barm.mode == BanditSpecController::Drafter::None) {
                if (!decode_one()) return false;
                bandit_spec_.update(barm, 1, now_ms() - bt0);
                return true;
            }
        }

        std::vector<int32_t> drafts;
        std::vector<float> confs;
        if (bandit_on) {
            if (barm.mode == BanditSpecController::Drafter::Suffix) {
                // select() only offers Suffix arms that fit the observed match.
                const int k = std::min<int>(barm.draft_len, proposal.tokens.size());
                drafts.assign(proposal.tokens.begin(), proposal.tokens.begin() + k);
            }
        } else if (suffix_drafter_ &&
                   (!dflash2_.is_loaded() || (proposal.expected_accept >= 1.5f && proposal.match_len >= 4))) {
            drafts = std::move(proposal.tokens);
        }

        // --draft-temp (stochastic draft): only when the target itself samples
        // (--temp > 0). Resolved Td < 0 -> target temperature; Td == 0 -> the
        // deterministic argmax walk (identical to the legacy draft stream).
        // The realized per-position proposal q' feeds exact min(1, p/q')
        // verification below. Suffix drafts stay deterministic (q = 1).
        bool drafts_stochastic = false;
        double  q_probs[15][16];
        int32_t q_toks[15][16];
        if (drafts.empty()) {
            if (!dflash2_.is_loaded()) return decode_one(); // under bandit, select() only yields feasible arms
            const int limit = std::max(1, std::min(bandit_on ? barm.draft_len : dflash2_n_draft_, avail - 1));
            const float td = (sampling_.temperature > 0.0f) ? sampling_.draft_temp() : 0.0f;
            drafts_stochastic = (td > 0.0f);
            if (!dflash2_.draft_block(limit, pos0, cur_tok, drafts, confs, ps, err,
                                      td, drafts_stochastic ? &rng_ : nullptr,
                                      drafts_stochastic ? &q_probs[0][0] : nullptr,
                                      drafts_stochastic ? &q_toks[0][0] : nullptr)) return false;
        }
        // UKA_UNISPEC=1: estimate per-draft acceptance confidence from the
        // confidence-weighted n-gram scorer. This feeds the verify-length
        // optimizer below — suffix drafts otherwise carry no confidences.
        if (uni_on && !drafts.empty() && confs.empty()) {
            int32_t uctx[33];
            const size_t un = std::min(cached_tokens_.size(), size_t(32));
            std::copy_n(cached_tokens_.end() - un, un, uctx);
            uctx[un] = cur_tok;
            confs.resize(drafts.size());
            unispec_.confidences(uctx, static_cast<int32_t>(un + 1),
                                 drafts.data(), static_cast<int32_t>(drafts.size()),
                                 confs.data());
        }
        double t1 = prof ? now_ms() : 0.0;
        const int K_draft = static_cast<int>(drafts.size());
        int K = K_draft;
        if (!confs.empty() && K_draft >= 3) {
            auto verify_cost = [&](int T) -> double {
                if (exl3_) {
                    // R9700 + 8060S, fixed-T DFlash2 verify in milliseconds.
                    static constexpr double costs[] = {0, 0, 35, 37, 41, 49, 52, 54, 57};
                    return T <= 8 ? costs[T] : costs[8] + 4.0 * (T - 8);
                }
                // Calibrated from real DFlash2 + verify timings (T=3 ~42ms, T=4 ~43ms, T=6 ~55ms)
                static constexpr double kCosts[9] = {0.0, 22.0, 34.0, 42.0, 43.0, 49.0, 55.0, 60.0, 65.0};
                return (T <= 8) ? kCosts[T] : (58.0 + 5.5 * double(T - 8));
            };
            double survival = 1.0;
            double exp_toks = 1.0;
            double best_eff = 0.0;
            int best_T = std::min(4, K_draft + 1);
            for (int p = 0; p < K_draft; ++p) {
                const double q = std::clamp(double(confs[p]), 0.01, 0.995);
                survival *= q;
                exp_toks += survival;
                const int T_cand = p + 2;
                // GGUF prefers pre-graphed T in {2, 3, 4, 6, 8} or K_draft + 1; EXL3 has no verify graphs.
                if (exl3_ || v_graphs_[T_cand].ready || T_cand == K_draft + 1) {
                    const double eff = exp_toks / verify_cost(T_cand);
                    if (eff > best_eff) {
                        best_eff = eff;
                        best_T = T_cand;
                    }
                }
            }
            K = best_T - 1;
        }

        std::vector<int32_t> verify_toks;
        verify_toks.reserve(K + 1);
        verify_toks.push_back(cur_tok);
        for (int d = 0; d < K; ++d) verify_toks.push_back(drafts[d]);

        const int32_t ple_prev_snap[2] = {ple_prev_[0], ple_prev_[1]};
        std::vector<int32_t> preds;
        if (!verify_tokens_batch(verify_toks, preds, err)) return false;
        double t2 = prof ? now_ms() : 0.0;

        int n_acc = 0;
        const bool update_sampling_history = suffix_drafter_ && use_host_sampling() && sampling_.repeat_penalty > 1.0f;
        if (update_sampling_history) {
            cached_tokens_.push_back(cur_tok);
            hist_note_appended(cached_tokens_.size() - 1, 1);
        }
        // preds has one entry per *verified* row; HybridSpec may have pruned
        // tail candidates at the layer-0 router, so bound the accept walk by
        // preds.size() (identical to K+1 when pruning is off).
        const int vrows = static_cast<int>(preds.size());
        // When the verify lm head ran fused it already applied ban/repeat
        // penalties into preds — skip the per-position sampling loop.
        if (use_host_sampling() && !last_verify_fused_) {
            const int V = static_cast<int>(tok_.vocab_size());
            int32_t bonus_tok = 0;
            bool rejected = false;
            for (int p = 0; p < K && p + 1 < vrows; ++p) {
                bool acc_p = false;
                int32_t tok_p = 0;
                const int32_t* qt = drafts_stochastic ? q_toks[p]  : nullptr;
                const double*  qp = drafts_stochastic ? q_probs[p] : nullptr;
                const int      qn = drafts_stochastic ? 16 : 0;
                sample_verify_step(v_logits_ + size_t(p) * V, V, verify_toks[p + 1],
                                   qt, qp, qn, acc_p, tok_p, ps);
                if (acc_p) {
                    out_tokens.push_back(verify_toks[p + 1]);
                    if (update_sampling_history) {
                        cached_tokens_.push_back(tok_p);
                        hist_note_appended(cached_tokens_.size() - 1, 1);
                    }
                    ++n_acc;
                } else {
                    bonus_tok = tok_p;
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                bonus_tok = sample_from_logits(v_logits_ + size_t(std::min(K, vrows - 1)) * V, V, ps);
            }
            out_tokens.push_back(bonus_tok);
        } else {
            while (n_acc < K && n_acc + 1 < vrows && preds[n_acc] == verify_toks[n_acc + 1]) {
                out_tokens.push_back(verify_toks[n_acc + 1]);
                ++n_acc;
            }
            out_tokens.push_back(preds[n_acc]);
        }
        if (hybridspec_) hybridspec_ctl_.observe_accept(n_acc, vrows - 1);
        const int n_keep = n_acc + 1;
        if (expert_aware_) expert_note_accepted(verify_toks.data(), n_keep);
        if (!update_sampling_history) {
            const size_t hist_base = cached_tokens_.size();
            cached_tokens_.insert(cached_tokens_.end(), verify_toks.begin(), verify_toks.begin() + n_keep);
            hist_note_appended(hist_base, n_keep);
        }
        if (suffix_drafter_) suffix_drafter_->append_tokens(verify_toks.data(), n_keep);
        if (uni_on) {
            unispec_.note_committed(verify_toks.data(), n_keep);
            unispec_.note_round(n_acc, K);
        }

        if (n_keep < static_cast<int>(verify_toks.size())) {
            rollback_verified_state(pos0, n_keep, ple_prev_snap, verify_toks, ps);
        } else if (parity_pool_) {
            // Full accept: the scratch slot already holds the committed state —
            // commit by an O(1) parity flip (0B copied).
            gdn_parity_ ^= 1;
        }
        double t3 = 0.0;
        if (prof) { hipStreamSynchronize(ps); t3 = now_ms(); }

        if (dflash2_.is_loaded() && !dflash2_.commit_context(v_dflash_cap_, n_keep, pos0, ps, err)) {
            return false;
        }
        if (dflash2_.is_loaded() && d_dflash_cap_) {
            const size_t row_elems = size_t(spec_tap_width(static_cast<int>(model_.config().embedding_length)));
            hipMemcpyAsync(d_dflash_cap_, v_dflash_cap_ + size_t(n_keep - 1) * row_elems,
                           row_elems * sizeof(float), hipMemcpyDeviceToDevice, ps);
        }
        if (prof) {
            hipStreamSynchronize(ps);
            double t4 = now_ms();
            static int df_step_cnt = 0;
            if (++df_step_cnt <= 8) {
                std::fprintf(stderr, "\n[uka-%s-prof step=%d acc=%d/%d] total=%.2fms | draft=%.2f | verify=%.2f | rollback=%.2f | commit=%.2f\n",
                             confs.empty() ? "suffix" : "dflash2", df_step_cnt, n_acc, K, t4 - t0, t1 - t0, t2 - t1, t3 - t2, t4 - t3);
                std::fflush(stderr);
            }
        }
        if (bandit_on) {
            // Sync so the async rollback/commit tail is priced into the reward.
            // The selected arm is reported (not the realized K): per-step
            // confidence trimming is part of the arm's policy.
            hipStreamSynchronize(ps);
            if (gdn_commit_stream_) hipStreamSynchronize(gdn_commit_stream_);
            bandit_spec_.update(barm, n_acc + 1, now_ms() - bt0);
        }
        out_n_draft = K;
        out_n_acc = n_acc;
        return true;
    }

    // ---- MTP Speculative Path ----
    const int K = std::min(mtp_n_draft_, avail - 1);

    // 1. Draft K tokens on R9700-resident MTP drafter!
    std::vector<int32_t> verify_toks;
    verify_toks.reserve(K + 1);
    verify_toks.push_back(cur_tok);

    int32_t prev_tok = cur_tok;
    const float* R_in = d_R_; // exact main-model hidden state at pos0 - 1
    for (int d = 0; d < K; ++d) {
        int32_t draft_tok = 0;
        if (!mtp_.step(prev_tok, R_in, pos0 - 1 + d, true, &draft_tok, mtp_R_chain_, ps, err)) {
            return false;
        }
        verify_toks.push_back(draft_tok);
        prev_tok = draft_tok;
        R_in = mtp_R_chain_;
    }
    double t1 = prof ? now_ms() : 0.0;

    // 2. Verify all K + 1 tokens in ONE parallel batched pass of the main model!
    const int32_t ple_prev_snap[2] = {ple_prev_[0], ple_prev_[1]};
    std::vector<int32_t> preds;
    if (!verify_tokens_batch(verify_toks, preds, err)) return false;
    double t2 = prof ? now_ms() : 0.0;

    // 3. Exact lossless greedy / rejection-sampling acceptance check!
    int n_acc = 0;
    // preds has one entry per *verified* row; HybridSpec may have pruned tail
    // candidates at the layer-0 router (identical to K+1 when pruning is off).
    const int vrows = static_cast<int>(preds.size());
    // A fused verify lm head already applied ban/repeat penalties into preds.
    if (use_host_sampling() && !last_verify_fused_) {
        const int V = static_cast<int>(tok_.vocab_size());
        int32_t bonus_tok = 0;
        bool rejected = false;
        for (int p = 0; p < K && p + 1 < vrows; ++p) {
            bool acc_p = false;
            int32_t tok_p = 0;
            // MTP drafts are produced by an on-GPU argmax: deterministic
            // proposal (q = point mass), so --draft-temp does not apply here.
            sample_verify_step(v_logits_ + size_t(p) * V, V, verify_toks[p + 1],
                               nullptr, nullptr, 0, acc_p, tok_p, ps);
            if (acc_p) {
                out_tokens.push_back(verify_toks[p + 1]);
                ++n_acc;
            } else {
                bonus_tok = tok_p;
                rejected = true;
                break;
            }
        }
        if (!rejected) {
            bonus_tok = sample_from_logits(v_logits_ + size_t(std::min(K, vrows - 1)) * V, V, ps);
        }
        out_tokens.push_back(bonus_tok);
    } else {
        while (n_acc < K && n_acc + 1 < vrows && preds[n_acc] == verify_toks[n_acc + 1]) {
            out_tokens.push_back(verify_toks[n_acc + 1]);
            ++n_acc;
        }
        // Always append the bonus token from main model at index n_acc!
        out_tokens.push_back(preds[n_acc]);
    }
    if (hybridspec_) hybridspec_ctl_.observe_accept(n_acc, vrows - 1);
    const int n_keep = n_acc + 1;
    const size_t hist_base = cached_tokens_.size();
    cached_tokens_.insert(cached_tokens_.end(), verify_toks.begin(), verify_toks.begin() + n_keep);
    hist_note_appended(hist_base, n_keep);
    if (suffix_drafter_) suffix_drafter_->append_tokens(verify_toks.data(), n_keep);

    // 4. Copy the exact main-model hidden state of the last kept token into d_R_!
    hipMemcpyAsync(d_R_, v_R_out_ + size_t(n_acc) * hc_dim, size_t(hc_dim) * sizeof(float), hipMemcpyDeviceToDevice, ps);

    // 5. Rollback GDN/PLE state if not all drafts were accepted; on a full
    // accept the parity-pool scratch already holds the committed state.
    if (n_keep < static_cast<int>(verify_toks.size())) {
        rollback_verified_state(pos0, n_keep, ple_prev_snap, verify_toks, ps);
    } else if (parity_pool_) {
        gdn_parity_ ^= 1;
    }
    double t3 = 0.0;
    if (prof) { hipStreamSynchronize(ps); t3 = now_ms(); }

    // 6. Sync MTP KV cache with true main-model hidden states for accepted drafts 0..n_acc-1
    // (pos0 - 1 was already filled by Draft 0 using true d_R_!)
    for (int j = 0; j < n_acc; ++j) {
        if (!mtp_.step(verify_toks[j + 1], v_R_out_ + size_t(j) * hc_dim, pos0 + j, false, nullptr, nullptr, ps, err)) {
            return false;
        }
    }
    if (prof) {
        hipStreamSynchronize(ps);
        double t4 = now_ms();
        static int step_cnt = 0;
        if (++step_cnt <= 5) {
            std::fprintf(stderr, "\n[uka-mtp-prof step=%d acc=%d/%d] total=%.2fms | draft=%.2f | verify=%.2f | rollback=%.2f | sync=%.2f\n",
                         step_cnt, n_acc, K, t4 - t0, t1 - t0, t2 - t1, t3 - t2, t4 - t3);
            std::fflush(stderr);
        }
    }

    out_n_draft = K;
    out_n_acc = n_acc;
    return true;
}

// ============================================================================
// DFly2 Native Drafter (--dfly2) — host reference path
// ============================================================================

// One speculative round driven by the DFly2 student: the paired QSA layers'
// committed KV + the last decode's indexer tile selection are staged to host
// (KV Share / Index Share), dfly2_draft_forward produces the draft block, and
// the standard target verify/accept/rollback pipeline decides the commit.
// The D2H staging makes this the correctness reference; the zero-copy device
// path lands with the dfly2_qsa_ops.hip kernels.
bool UkaEngine::speculative_step_dfly2(int32_t cur_tok, std::vector<int32_t>& out_tokens,
                                       int& out_n_draft, int& out_n_acc, std::string& err) {
    const Dfly2Config& dc = dfly2_ckpt_.cfg;
    const auto& cfg = model_.config();
    const int pos0  = cur_pos_;
    const int H     = int(cfg.embedding_length);
    const int n_kv  = int(cfg.head_count_kv);
    const int hd    = int(cfg.key_length);
    const int avail = max_seq_ - cur_pos_;

    hipSetDevice(rt_.primary().id);
    hipStream_t ps = rt_.primary_stream();

    const bool prof = (std::getenv("UKA_PROF") != nullptr);
    auto now_ms = []() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double t0 = prof ? now_ms() : 0.0;

    // ---- 1. Stage paired-layer context on host -----------------------------
    // Committed positions are 0..pos0-1 (cur_tok at pos0 is still pending, so
    // its cache row is excluded by both the anchor cap and kv_len).
    const int kv_len = pos0;
    const int64_t slab = int64_t(kv_len) * hd;
    Dfly2QsaKvView kv[kDfly2Pairs];
    Dfly2SparseIndex idx[kDfly2Pairs];
    std::vector<int32_t> dense_tiles[kDfly2Pairs];
    // Host staging is only for the CPU reference path — the GPU path reads the
    // FP16 caches zero-copy; INT8 caches use the export dequantization path.
    if (kv_len > 0 && (!dfly2_gpu_ready_ || kv_int8_)) {
        dfly2_h_kv_.resize(size_t(kDfly2Pairs) * 2 * n_kv * size_t(slab));
        if (kv_int8_) {
            dfly2_h_kv_q8_.resize(size_t(slab));
            dfly2_h_kv_sc_.resize(size_t(slab) / 32);
        }
        if (!dfly2_fetch_kv(0, kv_len, dfly2_h_kv_.data(), err)) return false;
        if (dfly2_gpu_ready_ && !dfly2_gpu_stage_kv(dfly2_gpu_, dfly2_h_kv_.data(), dfly2_h_kv_.size(), err)) return false;
        for (int i = 0; i < kDfly2Pairs; ++i) {
            kv[i].k = dfly2_h_kv_.data() + (size_t(i) * 2 + 0) * n_kv * size_t(slab);
            kv[i].v = dfly2_h_kv_.data() + (size_t(i) * 2 + 1) * n_kv * size_t(slab);
            kv[i].n_kv = n_kv;
            kv[i].hd = hd;
            kv[i].head_stride = slab;
            kv[i].seq_stride = hd;
            kv[i].len = kv_len;
        }
    }
    for (int i = 0; i < kDfly2Pairs; ++i) {
        idx[i].tile_size = dc.tile_size;
        idx[i].anchor_pos = pos0;
        idx[i].local_tiles = dc.local_tiles;   // forced local window union
        if (dfly2_dec_tile_cnt_[i] > 0) {
            // Index Share: the selection the target indexer made for the
            // anchor (captured during the decode that produced it and
            // retained across the verify pass — batched verify runs dense
            // QSA and computes no selection; design doc §2.4).
            idx[i].tile_ids = dfly2_dec_tiles_[i];
            idx[i].n_tiles = dfly2_dec_tile_cnt_[i];
        } else if (kv_len > 0) {
            // No indexer capture (short context / first step): dense context,
            // matching the target's own dense attention below indexer_top_k.
            const int nt = (kv_len + dc.tile_size - 1) / dc.tile_size;
            dense_tiles[i].resize(size_t(nt));
            for (int t = 0; t < nt; ++t) dense_tiles[i][size_t(t)] = t;
            idx[i].tile_ids = dense_tiles[i].data();
            idx[i].n_tiles = nt;
        }
    }

    // anchor_hidden = the target's final hidden (lm_head input) of the last
    // committed token — retained from vb_mixed_[n_acc] after each verify
    // accept, or d_mixed_ after a plain decode (same tensor the teacher
    // export serializes as rec.final_hidden). pos0 == 0: no previous token.
    // taps = the 5-tap stream-mean capture of the same token (retained from
    // v_dflash_cap_ after verify accepts, or the decode-time d_dflash_cap_).
    const float* anchor_hid_dev =
        (dc.has_mtp_fusion && pos0 > 0)
            ? (dfly2_anchor_valid_ ? dfly2_d_anchor_hid_ : d_mixed_) : nullptr;
    const float* taps_dev =
        (dc.has_tap_fusion && pos0 > 0)
            ? (dfly2_anchor_valid_ ? dfly2_d_anchor_taps_ : d_dflash_cap_) : nullptr;
    // The host path needs CPU copies; the GPU path consumes the device
    // pointers directly.
    const float* anchor_hidden = nullptr;
    const float* taps_host = nullptr;
    if (!dfly2_gpu_ready_) {
        if (anchor_hid_dev) {
            dfly2_h_mixed_.resize(size_t(H));
            if (hipMemcpy(dfly2_h_mixed_.data(), anchor_hid_dev,
                          size_t(H) * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
                err = "DFly2 anchor-hidden D2H failed";
                return false;
            }
            anchor_hidden = dfly2_h_mixed_.data();
        }
        if (taps_dev) {
            dfly2_h_anchor_taps_.resize(size_t(5) * H);
            if (hipMemcpy(dfly2_h_anchor_taps_.data(), taps_dev,
                          size_t(spec_tap_width(H)) * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
                err = "DFly2 anchor-taps D2H failed";
                return false;
            }
            taps_host = dfly2_h_anchor_taps_.data();
        }
    }

    // ---- 2. Draft forward (GPU path when staged, else host reference) ------
    Dfly2DraftOutput dout;
    if (dfly2_gpu_ready_) {
        // Expand the sparse+local ctx position list per paired layer on host
        // (cheap: <= ~4K ints) and upload; KV views are zero-copy.
        Dfly2GpuPairCtx gctx[kDfly2Pairs];
        std::vector<int32_t> hpos[kDfly2Pairs];
        for (int i = 0; i < kDfly2Pairs; ++i) {
            const int l = kDfly2PairedLayers[i];
            Dfly2SparseIndex sel = idx[i];
            sel.anchor_pos = std::min(sel.anchor_pos, pos0);
            hpos[i].resize(size_t(dfly2_gpu_.pos_cap_));
            int np = 0;
            if (kv_len > 0)
                np = dfly2_expand_sparse_positions(sel, kv_len, hpos[i].data(), dfly2_gpu_.pos_cap_);
            if (np < 0) {
                // Dense fallback on a huge ctx can overflow pos_cap_ — degrade
                // to the forced local window (the indexer-captured path, which
                // is the norm, always fits).
                sel.tile_ids = nullptr;
                sel.n_tiles = 0;
                np = dfly2_expand_sparse_positions(sel, kv_len, hpos[i].data(), dfly2_gpu_.pos_cap_);
                if (np < 0) { err = "DFly2 ctx position overflow"; return false; }
            }
            if (np > 0 &&
                hipMemcpy(dfly2_gpu_.d_pos_[i], hpos[i].data(), size_t(np) * sizeof(int32_t),
                          hipMemcpyHostToDevice) != hipSuccess) {
                err = "DFly2 ctx-pos H2D failed";
                return false;
            }
            gctx[i].k = kv_int8_ ? (kv_len ? dfly2_gpu_.staged_kv + (size_t(i) * 2) * n_kv * slab : nullptr) : k_cache_[l];
            gctx[i].v = kv_int8_ ? (kv_len ? dfly2_gpu_.staged_kv + (size_t(i) * 2 + 1) * n_kv * slab : nullptr) : v_cache_[l];
            gctx[i].head_stride = int64_t(kv_int8_ ? kv_len : max_seq_) * hd;
            gctx[i].seq_stride  = hd;
            gctx[i].len = kv_len;
            gctx[i].pos = dfly2_gpu_.d_pos_[i];
            gctx[i].n_pos = np;
        }
        dout.n_slots = dc.block_size - 1;
        dout.top1_prob.resize(size_t(dout.n_slots));
        if (!dfly2_gpu_forward(dfly2_gpu_, dc, gctx, kDfly2Pairs,
                               cur_tok, pos0, anchor_hid_dev, taps_dev,
                               dout.tokens, dout.top1_prob, err, ps)) return false;
    } else {
        Dfly2DraftContext dctx{};
        dctx.kv = kv;
        dctx.index = idx;
        dctx.n_pairs = kDfly2Pairs;
        Dfly2DraftInput din{};
        din.anchor_token = cur_tok;
        din.anchor_pos = pos0;
        din.anchor_hidden = anchor_hidden;
        din.taps = taps_host;
        if (!dfly2_draft_forward(dfly2_ckpt_, dctx, din, dout, err)) return false;
    }

    const int K = std::min(dout.n_slots, avail - 1);
    if (K <= 0) {
        int32_t next = 0;
        if (!forward_token(cur_tok, next, err)) return false;
        out_tokens.push_back(next);
        return true;
    }
    std::vector<int32_t> verify_toks;
    verify_toks.reserve(size_t(K) + 1);
    verify_toks.push_back(cur_tok);
    for (int d = 0; d < K; ++d) verify_toks.push_back(dout.tokens[size_t(d)]);
    double t1 = prof ? now_ms() : 0.0;

    // ---- 3. Verify K + 1 rows on the target (unchanged pipeline) ------------
    const int32_t ple_prev_snap[2] = {ple_prev_[0], ple_prev_[1]};
    std::vector<int32_t> preds;
    if (!verify_tokens_batch(verify_toks, preds, err)) return false;
    double t2 = prof ? now_ms() : 0.0;

    int n_acc = 0;
    const int vrows = static_cast<int>(preds.size());
    if (use_host_sampling() && !last_verify_fused_) {
        const int V = static_cast<int>(tok_.vocab_size());
        int32_t bonus_tok = 0;
        bool rejected = false;
        for (int p = 0; p < K && p + 1 < vrows; ++p) {
            bool acc_p = false;
            int32_t tok_p = 0;
            // Deterministic proposal (host argmax): q = point mass.
            sample_verify_step(v_logits_ + size_t(p) * V, V, verify_toks[size_t(p) + 1],
                               nullptr, nullptr, 0, acc_p, tok_p, ps);
            if (acc_p) {
                out_tokens.push_back(verify_toks[size_t(p) + 1]);
                ++n_acc;
            } else {
                bonus_tok = tok_p;
                rejected = true;
                break;
            }
        }
        if (!rejected) {
            bonus_tok = sample_from_logits(v_logits_ + size_t(std::min(K, vrows - 1)) * V, V, ps);
        }
        out_tokens.push_back(bonus_tok);
    } else {
        while (n_acc < K && n_acc + 1 < vrows && preds[size_t(n_acc)] == verify_toks[size_t(n_acc) + 1]) {
            out_tokens.push_back(verify_toks[size_t(n_acc) + 1]);
            ++n_acc;
        }
        out_tokens.push_back(preds[size_t(n_acc)]);
    }
    if (hybridspec_) hybridspec_ctl_.observe_accept(n_acc, vrows - 1);
    const int n_keep = n_acc + 1;
    const size_t hist_base = cached_tokens_.size();
    cached_tokens_.insert(cached_tokens_.end(), verify_toks.begin(), verify_toks.begin() + n_keep);
    hist_note_appended(hist_base, n_keep);
    if (suffix_drafter_) suffix_drafter_->append_tokens(verify_toks.data(), n_keep);

    // ---- 4. Rollback / parity commit -----------------------------------------
    if (n_keep < static_cast<int>(verify_toks.size())) {
        rollback_verified_state(pos0, n_keep, ple_prev_snap, verify_toks, ps);
    } else if (parity_pool_) {
        gdn_parity_ ^= 1;
    }
    if (prof) {
        hipStreamSynchronize(ps);
        double t3 = now_ms();
        static int dfly2_step_cnt = 0;
        if (++dfly2_step_cnt <= 8) {
            std::fprintf(stderr, "\n[uka-dfly2-prof step=%d acc=%d/%d] total=%.2fms | draft=%.2f | verify=%.2f | rollback=%.2f\n",
                         dfly2_step_cnt, n_acc, K, t3 - t0, t1 - t0, t2 - t1, t3 - t2);
            std::fflush(stderr);
        }
    }
    // Retain the accepted anchor row's final hidden + tap capture on device —
    // they are the NEXT draft block's anchor_hidden/taps inputs (design doc
    // §2.1 slot0). vb_mixed_[n_acc] is the lm_head input of the last accepted
    // token; v_dflash_cap_[n_acc] its 5-tap stream-mean (captured by the
    // broadened gate above when the checkpoint has tap fusion).
    if (vb_mixed_ && dfly2_d_anchor_hid_) {
        hipMemcpyAsync(dfly2_d_anchor_hid_, vb_mixed_ + size_t(n_acc) * H,
                       size_t(H) * sizeof(float), hipMemcpyDeviceToDevice, ps);
        if (dc.has_tap_fusion && dfly2_d_anchor_taps_ && v_dflash_cap_) {
            hipMemcpyAsync(dfly2_d_anchor_taps_, v_dflash_cap_ + size_t(n_acc) * size_t(spec_tap_width(H)),
                           size_t(spec_tap_width(H)) * sizeof(float), hipMemcpyDeviceToDevice, ps);
        }
        dfly2_anchor_valid_ = true;
    }
    out_n_draft = K;
    out_n_acc = n_acc;
    return true;
}

// ============================================================================
// DFly2 Teacher Export (--export-dfly2)
// ============================================================================

// shared_head.safetensors provenance tag for a GGUF weight type (values are
// identical between a Q8_0 source and its UKA_Q8 device repack, so both map
// to "gguf_q8").
static std::string dfly2_gguf_head_source(TensorType t) {
    switch (t) {
        case TensorType::Q8_0:
        case TensorType::UKA_Q8: return "gguf_q8";
        case TensorType::F32:    return "gguf_f32";
        case TensorType::F16:    return "gguf_f16";
        case TensorType::BF16:   return "gguf_bf16";
        case TensorType::Q4_K:   return "gguf_q4_k";
        case TensorType::Q5_1:   return "gguf_q5_1";
        case TensorType::Q5_K:   return "gguf_q5_k";
        default: {
            std::string s = "gguf_";
            for (const char* p = quant_spec(t).name; *p; ++p)
                s += char(std::tolower(*p));
            return s;
        }
    }
}

bool UkaEngine::dfly2_export_shared_head(const std::string& dir, Dfly2ExportConfig& wc,
                                         std::string& err) {
    auto& sh = wc.shared_head;
    sh.vocab_size = wc.vocab_size;
    sh.hidden_size = wc.hidden_size;
    const size_t elems = size_t(sh.vocab_size) * size_t(sh.hidden_size);
    std::vector<uint16_t> embed(elems), head;
    if (exl3_) {
        // EXL3: embed_tokens is a dense BF16 checkpoint tensor (uploaded
        // bit-exact); lm_head is the quantized "lm_head" matrix whose host
        // dequantize is the engine's own exl3_dequantize reference.
        sh.embed_source = sh.head_source = "exl3";
        const void* data = nullptr;
        bool bf16 = false;
        if (!exl3_->dense("model.language_model.embed_tokens.weight",
                          {size_t(sh.vocab_size), size_t(sh.hidden_size)}, data, bf16, err)) {
            return false;
        }
        std::memcpy(embed.data(), data, elems * 2);
        sh.embed_dtype = bf16 ? "BF16" : "F16";
        Exl3Matrix m{};
        std::string head_err;
        if (exl3_->matrix("lm_head", m, head_err)) {
            const auto dense = exl3_dequantize(m);
            if (dense.size() != elems) {
                err = "DFly2 head export: EXL3 lm_head dequantize size mismatch";
                return false;
            }
            head.resize(elems);
            for (size_t i = 0; i < elems; ++i) head[i] = dfly2_f32_to_f16(dense[i]);
            sh.head_dtype = "F16";
        } else {
            sh.lm_head_tied = true;
            sh.head_dtype = sh.embed_dtype;
        }
    } else {
        // GGUF: the mmap'd tensors are the exact payload uploaded to the GPU
        // (output.weight's UKA_Q8 repack preserves the Q8_0 int8/scale values).
        const GgufTensor* emb = model_.find("token_embd.weight");
        if (!emb || emb->ndims != 2 || int64_t(emb->dims[0]) != sh.hidden_size ||
            int64_t(emb->dims[1]) != sh.vocab_size) {
            err = "DFly2 head export: token_embd.weight missing or misshaped";
            return false;
        }
        sh.embed_source = dfly2_gguf_head_source(emb->type);
        const bool emb_bf16 = emb->type == TensorType::BF16;
        if (!dfly2_dequantize_to_u16(emb->type, emb->ptr, emb->dims[1], emb->dims[0],
                                     emb_bf16, embed.data(), err)) {
            return false;
        }
        sh.embed_dtype = emb_bf16 ? "BF16" : "F16";
        const GgufTensor* out = model_.find("output.weight");
        if (out) {
            if (out->ndims != 2 || int64_t(out->dims[0]) != sh.hidden_size ||
                int64_t(out->dims[1]) != sh.vocab_size) {
                err = "DFly2 head export: output.weight misshaped";
                return false;
            }
            sh.head_source = dfly2_gguf_head_source(out->type);
            const bool head_bf16 = out->type == TensorType::BF16;
            head.resize(elems);
            if (!dfly2_dequantize_to_u16(out->type, out->ptr, out->dims[1], out->dims[0],
                                         head_bf16, head.data(), err)) {
                return false;
            }
            sh.head_dtype = head_bf16 ? "BF16" : "F16";
        } else {
            sh.lm_head_tied = true;
            sh.head_dtype = sh.embed_dtype;
            sh.head_source = sh.embed_source;
        }
    }
    const Dfly2HeadTensor tensors[2] = {
        {"embed_tokens.weight", embed.data(), sh.embed_dtype.c_str()},
        {"lm_head.weight", sh.lm_head_tied ? embed.data() : head.data(), sh.head_dtype.c_str()},
    };
    if (!dfly2_write_shared_head(dir, tensors, 2, sh, err)) return false;
    std::fprintf(stderr, "[uka] DFly2 shared head -> %s/shared_head.safetensors (%s, lm_head %s)\n",
                 dir.c_str(), sh.head_source.c_str(), sh.lm_head_tied ? "tied" : "untied");
    return true;
}

bool UkaEngine::load_dfly2(const std::string& dir, std::string& err) {
    if (dfly2_ckpt_.loaded) { err = "DFly2 drafter already loaded"; return false; }
    const auto& cfg = model_.config();
    Dfly2Config want{};
    want.n_layers       = 3;                           // 3-layer student
    want.hidden_size    = int(cfg.embedding_length);
    want.n_q_heads      = int(cfg.head_count);
    want.n_kv_heads     = int(cfg.head_count_kv);
    want.head_dim       = int(cfg.key_length);
    want.rope_dim       = int(cfg.rope_dim);
    want.rope_theta     = cfg.rope_freq_base;
    want.rms_eps        = cfg.rms_eps;
    want.vocab_size     = int(tok_.vocab_size());
    want.n_paired_layers = kDfly2Pairs;
    for (int i = 0; i < kDfly2Pairs; ++i) want.paired_layers[i] = kDfly2PairedLayers[i];
    want.topk_tiles     = int(cfg.indexer_top_k) / 32;
    if (!Dfly2Loader::load(dir, dfly2_ckpt_, err, want)) return false;
    // The pairing contract: every paired layer must be a QSA layer of this
    // target (the student's context KV + sparse index live in their caches).
    const int n_layers = int(layers_.size());
    for (int i = 0; i < kDfly2Pairs; ++i) {
        const int l = kDfly2PairedLayers[i];
        if (l >= n_layers || !layers_[l].is_qsa) {
            dfly2_ckpt_.reset();
            err = "DFly2: paired layer " + std::to_string(l) + " is not a QSA layer";
            return false;
        }
    }
    const Dfly2Config& dc = dfly2_ckpt_.cfg;
    // The draft block proposes block_size - 1 tokens; verify runs B rows.
    if (!init_verify_scratch(std::min(dc.block_size, kMaxVerifyT), err)) return false;
    // Draft-input retention: device buffers holding the last committed
    // token's final hidden + tap capture (filled by each verify accept).
    if (!dfly2_d_anchor_hid_ &&
        !alloc_vram(dfly2_d_anchor_hid_, size_t(dc.hidden_size), vram_allocs_, err)) return false;
    if (dc.has_tap_fusion) {
        if (!dfly2_d_anchor_taps_ &&
            !alloc_vram(dfly2_d_anchor_taps_, size_t(5) * dc.hidden_size, vram_allocs_, err)) return false;
        if (!d_dflash_cap_ &&
            !alloc_vram(d_dflash_cap_, size_t(5) * dc.hidden_size, vram_allocs_, err)) return false;
    }
    // Optional GPU student forward (UKA_DFLY2_GPU=1). INT8 KV is staged as FP16.
    if (std::getenv("UKA_DFLY2_GPU") != nullptr) {
        if (!dfly2_gpu_stage(dfly2_ckpt_, dfly2_gpu_, err)) return false;
        dfly2_gpu_ready_ = true;
    }
    std::fprintf(stderr,
                 "[uka] DFly2 drafter: %d layers H=%d Q=%d/KV=%d hd=%d %s head"
                 " (paired QSA {%d,%d,%d}, sparse %d+%d+%d tiles)\n",
                 dc.n_layers, dc.hidden_size, dc.n_q_heads, dc.n_kv_heads,
                 dc.head_dim, dc.tie_embeddings ? "tied" : "untied",
                 kDfly2PairedLayers[0], kDfly2PairedLayers[1], kDfly2PairedLayers[2],
                 dc.sink_tiles, dc.topk_tiles, dc.local_tiles);
    return true;
}

bool UkaEngine::enable_dfly2_export(const std::string& dir, std::string& err) {
    if (dfly2_exporter_) { err = "DFly2 export already enabled"; return false; }
    const auto& cfg = model_.config();
    const int n_layers = int(layers_.size());
    for (int i = 0; i < kDfly2Pairs; ++i) {
        const int l = kDfly2PairedLayers[i];
        if (l >= n_layers || !layers_[l].is_qsa) {
            err = "DFly2 export requires paired QSA layer " + std::to_string(l);
            return false;
        }
    }
    Dfly2ExportConfig wc{};
    wc.hidden_size = int(cfg.embedding_length);
    wc.n_paired_layers = kDfly2Pairs;
    for (int i = 0; i < 8; ++i) wc.paired_layers[i] = (i < kDfly2Pairs) ? kDfly2PairedLayers[i] : -1;
    wc.kv_heads = int(cfg.head_count_kv);
    wc.head_dim = int(cfg.key_length);
    wc.topk = 64;
    wc.tile_size = 32;
    wc.sink_tiles = 8;
    wc.topk_tiles = int(cfg.indexer_top_k) / 32;
    wc.local_tiles = 32;
    wc.vocab_size = int(tok_.vocab_size());
    wc.kv_int8_source = kv_int8_;
    if (!dfly2_export_shared_head(dir, wc, err)) return false;
    auto w = std::make_unique<Dfly2ShardWriter>();
    if (!w->open(dir, wc, err)) return false;
    dfly2_exporter_ = std::move(w);
    std::fprintf(stderr, "[uka] DFly2 teacher export -> %s (paired QSA {15,31,47})\n", dir.c_str());
    return true;
}

bool UkaEngine::dfly2_stage_prefill_tiles(int slot, int row0, const int32_t* dev_ids,
                                          const int32_t* dev_cnt, int ngroups,
                                          hipStream_t ps, std::string& err) {
    Dfly2TileSeg seg;
    seg.row0 = row0;
    seg.cnt.resize(size_t(ngroups));
    seg.ids.resize(size_t(ngroups) * kernels::kMaxSparseTiles);
    hipMemcpyAsync(seg.cnt.data(), dev_cnt, seg.cnt.size() * sizeof(int32_t), hipMemcpyDeviceToHost, ps);
    hipMemcpyAsync(seg.ids.data(), dev_ids, seg.ids.size() * sizeof(int32_t), hipMemcpyDeviceToHost, ps);
    // The device buffers are reused by the next QSA layer / micro-batch, so
    // the D2H must complete before those launches run.
    if (hipStreamSynchronize(ps) != hipSuccess) {
        err = "DFly2 tile staging sync failed";
        return false;
    }
    dfly2_tile_segs_[slot].push_back(std::move(seg));
    return true;
}

bool UkaEngine::dfly2_fetch_kv(int p0, int rows, uint16_t* dst, std::string& err) {
    const auto& cfg = model_.config();
    const int n_kv = int(cfg.head_count_kv);
    const int hd   = int(cfg.key_length);
    const int nsc  = hd / 32;
    const size_t slab = size_t(rows) * hd;
    for (int i = 0; i < kDfly2Pairs; ++i) {
        const int l = kDfly2PairedLayers[i];
        for (int kv = 0; kv < 2; ++kv) {
            for (int h = 0; h < n_kv; ++h) {
                uint16_t* out = dst + ((size_t(i) * 2 + kv) * n_kv + h) * slab;
                if (!kv_int8_) {
                    const auto& cache = kv ? v_cache_ : k_cache_;
                    const __half* src = cache[size_t(l)] + (size_t(h) * max_seq_ + p0) * hd;
                    if (hipMemcpy(out, src, slab * sizeof(__half), hipMemcpyDeviceToHost) != hipSuccess) {
                        err = "DFly2 KV D2H failed";
                        return false;
                    }
                } else {
                    const int8_t* q8 = (kv ? v_cache_q8_ : k_cache_q8_)[size_t(l)] + (size_t(h) * max_seq_ + p0) * hd;
                    const __half* sc = (kv ? v_scale_q8_ : k_scale_q8_)[size_t(l)] + (size_t(h) * max_seq_ + p0) * nsc;
                    if (hipMemcpy(dfly2_h_kv_q8_.data(), q8, slab, hipMemcpyDeviceToHost) != hipSuccess ||
                        hipMemcpy(dfly2_h_kv_sc_.data(), sc, slab / 32 * sizeof(__half), hipMemcpyDeviceToHost) != hipSuccess) {
                        err = "DFly2 KV-int8 D2H failed";
                        return false;
                    }
                    for (size_t e = 0; e < slab; ++e) {
                        out[e] = dfly2_f32_to_f16(float(dfly2_h_kv_q8_[e]) *
                                                  dfly2_f16_to_f32(uint16_t(dfly2_h_kv_sc_[e / 32])));
                    }
                }
            }
        }
    }
    return true;
}

bool UkaEngine::dfly2_export_range(int pos0, const int32_t* toks, int T, float* b_R,
                                   hipStream_t ps, std::string& err) {
    const auto& cfg = model_.config();
    const int H      = int(cfg.embedding_length);
    const int hc     = int(cfg.hc_count);
    const int hc_dim = H * hc;
    const int hc_lr  = int(cfg.hc_low_rank);
    const int n_kv   = int(cfg.head_count_kv);
    const int hd     = int(cfg.key_length);
    const int V      = int(tok_.vocab_size());
    const float eps  = cfg.rms_eps;
    const int topk   = dfly2_exporter_->config().topk;
    PfScratch& S = pf_scr_;

    if (!dfly2_logit_slab_ &&
        !alloc_vram(dfly2_logit_slab_, size_t(kDfly2SlabT) * V, vram_allocs_, err)) {
        return false;
    }
    dfly2_h_mixed_.resize(size_t(kDfly2SlabT) * H);
    dfly2_h_logits_.resize(size_t(kDfly2SlabT) * V);
    dfly2_h_kv_.resize(size_t(kDfly2Pairs) * 2 * n_kv * kDfly2SlabT * hd);
    if (kv_int8_) {
        dfly2_h_kv_q8_.resize(size_t(kDfly2SlabT) * hd);
        dfly2_h_kv_sc_.resize(size_t(kDfly2SlabT) * hd / 32);
    }
    dfly2_rec_hidden_.resize(size_t(H));
    dfly2_rec_kv_.resize(size_t(kDfly2Pairs) * 2 * n_kv * hd);
    dfly2_rec_sparse_.resize(size_t(kDfly2Pairs) * (kernels::kMaxSparseTiles + 1));
    dfly2_rec_topk_.resize(size_t(topk));
    dfly2_rec_tlg_.resize(size_t(topk));
    std::vector<float> topk_vals((size_t(topk)));

    // Batched projection: EXL3 matrices go per-row through the fp16 GEMV
    // (K is bounded by the hc_dim scratch slab); everything else uses the
    // tile8 WMMA GEMM which internally degrades to per-row GEMV for other
    // weight types.
    auto mm = [&](const DeviceTensor& w, const float* X, float* Y, int Tm, int N, int K) -> bool {
        if (exl3_ && w.matrix.valid()) {
            if (!dfly2_f16_a_) {
                if (!alloc_vram(dfly2_f16_a_, size_t(hc_dim), vram_allocs_, err) ||
                    !alloc_vram(dfly2_f16_b_, size_t(hc_dim), vram_allocs_, err)) return false;
            }
            if (K > hc_dim) { err = "DFly2 EXL3 export: K exceeds scratch"; return false; }
            for (int r = 0; r < Tm; ++r) {
                kernels::launch_f32_to_fp16(X + size_t(r) * K, dfly2_f16_a_, K, ps);
                if (launch_exl3_gemv_f16(w.matrix, reinterpret_cast<const _Float16*>(dfly2_f16_a_),
                                         Y + size_t(r) * N,
                                         reinterpret_cast<_Float16*>(dfly2_f16_b_), 1, ps) != hipSuccess) {
                    err = "DFly2 EXL3 GEMV failed";
                    return false;
                }
            }
        } else {
            kernels::launch_gemm(w.type, w.ptr, X, Y, Tm, N, K, ps);
        }
        return true;
    };

    for (int t0 = 0; t0 < T; t0 += kDfly2SlabT) {
        const int ts = std::min(kDfly2SlabT, T - t0);
        float* x_R = b_R + size_t(t0) * hc_dim;
        // Output HC collapse over the final-layer streams -> mixed [ts, H].
        kernels::launch_rms_norm_grouped(x_R, static_cast<const float*>(w_out_hc_norm_.ptr), S.xn, H, ts * hc, hc, eps, ps);
        if (!mm(w_out_hc_down_, S.xn, S.lo, ts, hc_lr, hc_dim)) return false;
        kernels::launch_gr_down_silu_batch(S.lo, ts, hc_lr, hc, ps);
        if (!mm(w_out_hc_up_, S.lo, S.gate_hc, ts, hc_dim, hc_lr)) return false;
        kernels::launch_gr_pre_gated_batch(S.xn, S.gate_hc, S.mixed, ts, H, hc, ps);
        // Teacher logits [ts, V] on the lazy slab.
        if (!mm(w_output_, S.mixed, dfly2_logit_slab_, ts, V, H)) return false;
        if (hipMemcpy(dfly2_h_mixed_.data(), S.mixed, size_t(ts) * H * 4, hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(dfly2_h_logits_.data(), dfly2_logit_slab_, size_t(ts) * V * 4, hipMemcpyDeviceToHost) != hipSuccess) {
            err = "DFly2 D2H failed"; return false;
        }
        if (!dfly2_fetch_kv(pos0 + t0, ts, dfly2_h_kv_.data(), err)) return false;

        for (int r = 0; r < ts; ++r) {
            const int t = t0 + r;
            const float* hid = dfly2_h_mixed_.data() + size_t(r) * H;
            for (int j = 0; j < H; ++j) dfly2_rec_hidden_[j] = dfly2_f32_to_f16(hid[j]);
            const float* lg = dfly2_h_logits_.data() + size_t(r) * V;
            float residual = 0.0f;
            dfly2_topk_residual(lg, V, topk, dfly2_rec_topk_.data(), topk_vals.data(), &residual);
            for (int j = 0; j < topk; ++j) dfly2_rec_tlg_[j] = dfly2_f32_to_f16(topk_vals[j]);
            // KV gather: staging is [pair][kv][head][row][hd] -> record [pair][kv][head][hd]
            for (int i = 0; i < kDfly2Pairs; ++i)
                for (int kv = 0; kv < 2; ++kv)
                    for (int h = 0; h < n_kv; ++h)
                        std::memcpy(dfly2_rec_kv_.data() + ((size_t(i) * 2 + kv) * n_kv + h) * hd,
                                    dfly2_h_kv_.data() + (((size_t(i) * 2 + kv) * n_kv + h) * ts + r) * hd,
                                    size_t(hd) * 2);
            // Sparse tiles: locate the query group covering row t in each paired layer.
            const int32_t* lists[kDfly2Pairs] = {};
            int cnts[kDfly2Pairs] = {};
            for (int i = 0; i < kDfly2Pairs; ++i) {
                for (const auto& seg : dfly2_tile_segs_[i]) {
                    const int ng = int(seg.cnt.size());
                    if (t < seg.row0 || t >= seg.row0 + ng * 16) continue;
                    const int gi = (t - seg.row0) / 16;
                    cnts[i] = seg.cnt[size_t(gi)];
                    lists[i] = seg.ids.data() + size_t(gi) * kernels::kMaxSparseTiles;
                    break;
                }
            }
            const int sp_n = dfly2_encode_sparse(dfly2_rec_sparse_.data(), kDfly2Pairs, lists, cnts);

            Dfly2Record rec{};
            rec.token_id = toks[t];
            rec.position_id = pos0 + t;
            rec.anchor_flag = 1;
            rec.final_hidden = dfly2_rec_hidden_.data();
            rec.kv_pairs = dfly2_rec_kv_.data();
            rec.sparse_i32 = dfly2_rec_sparse_.data();
            rec.sparse_n = sp_n;
            rec.topk_ids = dfly2_rec_topk_.data();
            rec.topk_logits = dfly2_rec_tlg_.data();
            rec.residual_mass = residual;
            if (!dfly2_exporter_->append_record(rec, err)) return false;
        }
    }
    return true;
}

bool UkaEngine::dfly2_export_decoded_token(int32_t token_id, int pos, hipStream_t ps, std::string& err) {
    const auto& cfg = model_.config();
    const int H    = int(cfg.embedding_length);
    const int n_kv = int(cfg.head_count_kv);
    const int hd   = int(cfg.key_length);
    const int V    = int(tok_.vocab_size());
    const int topk = dfly2_exporter_->config().topk;

    dfly2_h_mixed_.resize(size_t(H));
    dfly2_h_logits_.resize(size_t(V));
    dfly2_h_kv_.resize(size_t(kDfly2Pairs) * 2 * n_kv * hd);
    if (kv_int8_) {
        dfly2_h_kv_q8_.resize(size_t(hd));
        dfly2_h_kv_sc_.resize(size_t(hd) / 32);
    }
    dfly2_rec_hidden_.resize(size_t(H));
    dfly2_rec_kv_.resize(size_t(kDfly2Pairs) * 2 * n_kv * hd);
    dfly2_rec_sparse_.resize(size_t(kDfly2Pairs) * (kernels::kMaxSparseTiles + 1));
    dfly2_rec_topk_.resize(size_t(topk));
    dfly2_rec_tlg_.resize(size_t(topk));

    if (hipMemcpy(dfly2_h_mixed_.data(), d_mixed_, size_t(H) * 4, hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(dfly2_h_logits_.data(), d_logits_, size_t(V) * 4, hipMemcpyDeviceToHost) != hipSuccess) {
        err = "DFly2 decode D2H failed";
        return false;
    }
    if (!dfly2_fetch_kv(pos, 1, dfly2_h_kv_.data(), err)) return false;
    for (int j = 0; j < H; ++j) dfly2_rec_hidden_[j] = dfly2_f32_to_f16(dfly2_h_mixed_[j]);
    std::vector<float> topk_vals((size_t(topk)));
    float residual = 0.0f;
    dfly2_topk_residual(dfly2_h_logits_.data(), V, topk, dfly2_rec_topk_.data(), topk_vals.data(), &residual);
    for (int j = 0; j < topk; ++j) dfly2_rec_tlg_[j] = dfly2_f32_to_f16(topk_vals[j]);
    // rows == 1: staging layout [pair][kv][head][hd] already matches the record.
    std::memcpy(dfly2_rec_kv_.data(), dfly2_h_kv_.data(), dfly2_rec_kv_.size() * sizeof(uint16_t));
    const int32_t* lists[kDfly2Pairs] = {};
    int cnts[kDfly2Pairs] = {};
    for (int i = 0; i < kDfly2Pairs; ++i) {
        cnts[i] = dfly2_dec_tile_cnt_[i];
        lists[i] = dfly2_dec_tiles_[i];
    }
    const int sp_n = dfly2_encode_sparse(dfly2_rec_sparse_.data(), kDfly2Pairs, lists, cnts);

    Dfly2Record rec{};
    rec.token_id = token_id;
    rec.position_id = pos;
    rec.anchor_flag = 1;
    rec.final_hidden = dfly2_rec_hidden_.data();
    rec.kv_pairs = dfly2_rec_kv_.data();
    rec.sparse_i32 = dfly2_rec_sparse_.data();
    rec.sparse_n = sp_n;
    rec.topk_ids = dfly2_rec_topk_.data();
    rec.topk_logits = dfly2_rec_tlg_.data();
    rec.residual_mass = residual;
    return dfly2_exporter_->append_record(rec, err);
}

} // namespace uka
