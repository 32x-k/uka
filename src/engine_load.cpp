#include "engine_internal.hpp"
#include "engine_mix.hpp"
#include "uka/mix_vram.hpp"
#include "uka/env_flags.hpp"
#include "uka/direct_reader.hpp"
#include "uka/hot_profile.hpp"
#include "uka/kernels.hpp"
#include "uka/lmhead_fused.hpp"
#include "uka/prefill_kernels.hpp"
#include "uka/qwen4_kernels.hpp"
#include "uka/quant.hpp"

#include <sys/mman.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <functional>
#include <system_error>
#include <mutex>
#include <new>
#include <numeric>
#include <thread>
#include <unistd.h>

namespace uka {

using namespace engine_detail;

namespace {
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

bool gguf35_geometry(const Qwen4ExpConfig& cfg) {
    return cfg.embedding_length == 2048 && cfg.block_count == 40 && cfg.expert_count == 256;
}
} // namespace

static void prefetch_exl3(std::stop_token stop, const Exl3Checkpoint& checkpoint) noexcept {
    try {
        for (const auto& range : checkpoint.language_ranges(cold_checkpoint_file)) {
            if (stop.stop_requested()) return;
            prefetch_range(stop, range.path, range.first, range.end);
        }
    } catch (const std::exception&) {
        // Read-ahead is optional. Normal tensor loading handles file errors.
    }
}

void UkaEngine::init_exl3_direct_readers() {
    std::error_code ec;
    for (const auto& e : std::filesystem::directory_iterator(exl3_dir_, ec)) {
        if (e.path().extension() != ".safetensors" || PleNg8::is_shard(e.path())) continue;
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
            if (!exl3_status(hipEventSynchronize(exl3_hstage_ev_[b]), err)) return false;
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
        if (m.rows != int(it->shape[0]) || m.cols != int(it->shape[1]) || !exl3_supported_rate(m.bits_x2())) {
            err = "Unexpected projection dimensions or bitrate in " + path;
            return false;
        }
        if (!allocate(m.packed_bytes())) return false;
        lt_io_bytes_ += m.packed_bytes();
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
        if (load_hash_) load_hash_regions_.push_back({dst.ptr, m.packed_bytes(), true});
        hcp_proofs_.push_back({m.rows, m.cols, m.bits_x2(), m.packed_bytes(),
                               2u * (uint64_t(m.cols) + uint64_t(m.rows))});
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

    // Gather every expert's matrix views + packed byte sizes (serial safetensors lookups).
    std::vector<size_t> expert_bytes(count, 0), off(count + 1, 0);
    for (int id = 0; id < count; ++id) {
        auto& expert = lw.exl3_experts[id];
        std::string prefix = base + std::to_string(id) + ".";
        for (auto [proj, m] : {std::pair{"gate_proj", &expert.gate}, {"up_proj", &expert.up}, {"down_proj", &expert.down}}) {
            if (!exl3_->matrix(prefix + proj, *m, err)) return false;
            bool down = m == &expert.down;
            if (m->rows != (down ? 2560 : 640) || m->cols != (down ? 640 : 2560) ||
                !exl3_supported_rate(m->bits_x2())) {
                err = "Unsupported expert " + prefix + proj;
                return false;
            }
            exl3_low_rates_only_ &= m->cb == Exl3Codebook::MUL1 &&
                                    (m->bits_x2() == 4 || m->bits_x2() == 5);
            expert_bytes[id] += m->packed_bytes();
            // Every routed-expert matrix is a trellis view of its own payload;
            // proving them here is what lets the contract lane cover a
            // checkpoint whose dense weights are still GGUF.
            hcp_proofs_.push_back({m->rows, m->cols, m->bits_x2(), m->packed_bytes(),
                                   2u * (uint64_t(m->cols) + uint64_t(m->rows))});
        }
    }
    if (count > 0) {
        const int gu_rate = lw.exl3_experts[0].gate.bits_x2();
        const int dn_rate = lw.exl3_experts[0].down.bits_x2();
        bool gu_uniform = true, dn_uniform = true;
        for (int id = 0; id < count; ++id) {
            const auto& e = lw.exl3_experts[id];
            gu_uniform &= e.gate.bits_x2() == gu_rate && e.up.bits_x2() == gu_rate &&
                          e.gate.cb == Exl3Codebook::MUL1 && e.up.cb == Exl3Codebook::MUL1;
            dn_uniform &= e.down.bits_x2() == dn_rate && e.down.cb == Exl3Codebook::MUL1;
        }
        lw.exl3_gate_up_rate_x2 = gu_uniform ? gu_rate : 0;
        lw.exl3_down_rate_x2 = dn_uniform ? dn_rate : 0;
        lw.exl3_mixed_format = !lw.exl3_gate_up_rate_x2 || !lw.exl3_down_rate_x2;
        exl3_mixed_format_ |= lw.exl3_mixed_format;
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
                if (!exl3_status(hipEventSynchronize(exl3_hstage_ev_[b]), err)) return false;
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

bool UkaEngine::upload_tensor(const std::string& name, DeviceTensor& dst, std::string& err) {
    if (mix_) return upload_mix_tensor(name, dst, err);
    if (exl3_) return upload_exl3_tensor(name, dst, err);
    const GgufTensor* external = name == "output.weight" ? native_head_.find(name) : nullptr;
    const GgufTensor* t = external ? external : model_.find(name);
    if (!t) {
        err = "Missing required tensor: " + name;
        return false;
    }
    lt_io_bytes_ += t->nbytes;
    // Large all-resident GGUF tensors and explicit direct reads both use
    // pinned staging to avoid faulting the mapping one page at a time.
    const DirectReader* gdr = external ? nullptr : gguf_reader(t->shard_idx);
    const auto& cfg = model_.config();
    const bool buffered = !external && !direct_load_ && gguf35_geometry(cfg) &&
                          hot_per_layer_ >= int(cfg.expert_count) && t->nbytes >= (64u << 10);
    auto stage_in = [&](void* dev) -> bool {
        auto fill = [&](uint8_t* buf, size_t off, size_t n) {
            if (buffered && DirectReader::read_buffered(
                    model_.shards()[t->shard_idx].fd, buf, t->data_offset + off, n)) return;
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
        if (gdr || buffered) {
            // The preceding repack and this transfer share repack_tmp_.
            // Order both the overwrite and the consumer across streams.
            if (!exl3_status(hipStreamSynchronize(rt_.primary_stream()), err) ||
                !stage_in(repack_tmp_) ||
                !exl3_status(hipStreamSynchronize(rt_.primary_xfer_stream()), err)) {
                hipFree(dst_p);
                return false;
            }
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

    // PLE conv weights are stored as F16 in GGUF, while every PLE conv kernel
    // consumes F32 taps. Convert once at upload; reading the raw F16 bytes as
    // float otherwise makes half of the tap reads run past the allocation.
    if (t->type == TensorType::F16 && name.ends_with("ple_conv1d.weight")) {
        const size_t elems = size_t(t->dims[0]) * t->dims[1] * t->dims[2] * t->dims[3];
        std::vector<float> host(elems);
        const auto* src = reinterpret_cast<const uint16_t*>(t->ptr);
        for (size_t i = 0; i < elems; ++i) host[i] = f16_to_f32_host(src[i]);
        void* fp = nullptr;
        hipError_t fst = hipMalloc(&fp, elems * sizeof(float));
        if (fst != hipSuccess) {
            err = "hipMalloc failed for f32 " + name + ": " + hipGetErrorString(fst);
            return false;
        }
        fst = hipMemcpyAsync(fp, host.data(), elems * sizeof(float), hipMemcpyHostToDevice, rt_.primary_stream());
        if (fst != hipSuccess) {
            hipFree(fp);
            err = "hipMemcpyAsync failed for f32 " + name + ": " + hipGetErrorString(fst);
            return false;
        }
        dst.ptr = fp;
        dst.type = TensorType::F32;
        dst.nbytes = elems * sizeof(float);
        vram_allocs_.push_back(fp);
        if (load_hash_) load_hash_regions_.push_back({fp, dst.nbytes, true});
        return true;
    }

    void* p = nullptr;
    hipError_t st = hipMalloc(&p, t->nbytes);
    if (st != hipSuccess) {
        err = "hipMalloc failed for " + name + ": " + hipGetErrorString(st);
        return false;
    }
    if (gdr || buffered) {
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

bool UkaEngine::load(const std::string& model_dir, int max_seq, int hot_experts_per_layer, std::string& err, bool kv_int8, bool hot_uniform, const std::string& exl3_dir,
                     const std::string& native_head_path, const std::string& ple_path, const std::string& twx_path, uint64_t mtp_weight_bytes) {
    unload();
    const bool mix_model = std::filesystem::path(model_dir).extension() == ".mix";
    uint64_t mix_head_available = 0;
    if (!mix_model && !ple_path.empty()) {
        err = "--ple requires a MIX1 model";
        return false;
    }
    if (!mix_model && !twx_path.empty()) {
        err = "--twx requires a MIX1 model";
        return false;
    }
    if (mix_model && (max_seq <= 0 || max_seq > 1048576 || kv_int8 ||
                      !exl3_dir.empty() || !native_head_path.empty())) {
        err = "MIX1 requires FP16 KV, context 1..1048576, and a standalone MIX1 model";
        return false;
    }
    if (!native_head_path.empty() && !exl3_dir.empty()) {
        err = "--native-head-gguf is only supported with the GGUF backend";
        return false;
    }
    // A rejected MIX1 checkpoint can leave a prefix of its layers in VRAM.
    // Release that prefix before returning to the caller.
    auto release_failed_mix = [](UkaEngine* engine) { engine->unload(); };
    std::unique_ptr<UkaEngine, decltype(release_failed_mix)> load_guard(
        mix_model ? this : nullptr, release_failed_mix);
    LoadPhaseTimer lt;
    if (const char* e = std::getenv("UKA_DIRECT_LOAD")) direct_load_ = e[0] != '0';
    if (const char* e = std::getenv("UKA_LOAD_HASH")) load_hash_ = e[0] != '0';
    max_seq_ = max_seq;
    hot_per_layer_ = hot_experts_per_layer;
    kv_int8_ = kv_int8;
    hot_uniform_ = hot_uniform;
    native_head_path_.clear();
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

    std::jthread prefetch;
    if (mix_model) {
        ple_hist_dev_ = nullptr;
        if (!open_mix(model_dir, ple_path, twx_path, err)) return false;
        // The directory scan checks sparse padding across the whole file.
        // Start sequential read-ahead after those checks so it can overlap
        // packing and upload without competing with the scan.
        try {
            prefetch = std::jthread(prefetch_checkpoint_file, model_dir);
        } catch (const std::system_error&) {
            // The same demand-paged loader works without a reader thread.
        }
        const auto budget = mix_vram_budget(std::getenv("UKA_VRAM_BUDGET_GIB"));
        if (!budget) {
            err = "UKA_VRAM_BUDGET_GIB must be a positive finite number";
            return false;
        }
        const auto mode = [](const char* value) {
            if (!value || !*value) return OffloadMode::Auto;
            return value[0] == '1' ? OffloadMode::Helper : OffloadMode::Local;
        };
        const auto kv = mode(kv_offload_override());
        const auto twx = mode(std::getenv("UKA_TWX_8060S_EXEC"));
        const auto& reader = *mix_->reader;
        uint64_t weights = reader.header().data.count;
        // Plain BF16 tensors expand to FP32. HC projections also retain a
        // packed BF16 mirror. External PLE lookup data stays on the host.
        for (const auto& e : reader.entries()) {
            const auto& enc = reader.encoding(e.index);
            if (std::string_view(enc.scheme) != "plain" ||
                mix::DType(enc.planes[0].dtype) != mix::DType::bf16) continue;
            weights += e.record.bytes;
            if (e.name.contains("input_mix_weight") || e.name.contains("block_inject_weight"))
                weights += e.record.bytes;
        }
        auto v = estimate_mix_vram(model_.config(), max_seq, weights, bool(twx_model_),
                                   kv_fp16_index_env_enabled(), mtp_weight_bytes);
        // Keep the single-device runtime (including graph capture) intact
        // when no helper is requested. Resolve availability before upload.
        const bool request = place_mix(v, budget, true, kv, twx).kv;
        if (!rt_.init(err, !request)) return false;
        const bool helper = rt_.has_helper() && rt_.helper().arch.starts_with("gfx1151");
        if (request && helper && !twx_model_)
            v = estimate_mix_vram(model_.config(), max_seq, weights, false, true, mtp_weight_bytes);
        if (request && helper && kv_prefetch_enabled()) {
            const auto& shape = model_.config();
            v.scratch += kv_extra_stage_bytes(max_seq, shape.head_count_kv, shape.key_length,
                                              kMixPrefillStagedContext);
        }
        const auto plan = place_mix(v, budget, helper, kv, twx);
        if (budget > plan.primary) mix_head_available = budget - plan.primary;
        kv_offload_ = plan.kv;
        twx_helper_ = plan.twx;
        const double g = kVramGiB;
        std::fprintf(stderr, "[uka] VRAM GiB weights=%.3f gdn=%.3f scratch=%.3f mtp=%.3f "
                     "kv=%.3f index=%.3f twx=%.3f local=%.3f budget=%.3f primary=%.3f "
                     "KV=%s(%s) TWX=%s(%s)%s\n",
                     v.weights/g, v.gdn/g, v.scratch/g, v.mtp/g, v.kv/g, v.index/g, v.twx/g,
                     v.local()/g, budget/g, plan.primary/g, plan.kv ? "8060S" : "local",
                     request && !helper ? "no gfx1151" : kv != OffloadMode::Auto ? "manual" :
                     plan.kv ? "over budget" : "fits",
                     !v.twx ? "off" : plan.twx ? "8060S" : "local",
                     !v.twx || !plan.kv ? "inactive" : twx != OffloadMode::Auto ? "manual" :
                     plan.twx ? "over budget" : "fits", plan.primary > budget ? " OVER BUDGET" : "");
        if (kv == OffloadMode::Helper && !helper) {
            err = "MIX1 KV offload requires a gfx1151 8060S helper";
            return false;
        }
        if (!plan.kv && max_seq > (twx_model_ ? 131072 : 4096)) {
            err = "MIX1 local KV supports up to 4096 tokens (131072 with --twx); "
                  "longer contexts require --kv-offload-8060s";
            return false;
        }
    } else if (!rt_.init(err)) return false;
    std::fprintf(stderr, "[uka] Primary: %s (%s, %.2f GiB) | Helper: %s (%s)\n",
                 rt_.primary().name.c_str(), rt_.primary().arch.c_str(),
                 rt_.primary().vram_bytes / (1024.0 * 1024.0 * 1024.0),
                 rt_.has_helper() ? rt_.helper().name.c_str() : "none",
                 rt_.has_helper() ? rt_.helper().arch.c_str() : "-");
    lt.mark("rt_init");

    if (mix_) {
        if (!rt_.primary().arch.starts_with("gfx1201")) {
            err = "MIX1 requires a gfx1201 device";
            return false;
        }
        if (twx_model_ && !upload_twx(err)) return false;
        if (twx_enabled_) {
            if (const char* value = std::getenv("UKA_TWX_M")) {
                char* end = nullptr;
                const long parsed = std::strtol(value, &end, 10);
                if (!end || *end || parsed < 512 || parsed > 2048) {
                    err = "UKA_TWX_M must be an integer in [512,2048] compressed blocks";
                    return false;
                }
                twx_m_blocks_ = int(parsed);
            }
            if (const char* value = std::getenv("UKA_TWX_MIN_SEQ")) {
                char* end = nullptr;
                const long parsed = std::strtol(value, &end, 10);
                if (!end || *end || parsed < 0 || parsed > max_seq_) {
                    err = "UKA_TWX_MIN_SEQ must be an integer in [0,max-seq]";
                    return false;
                }
                twx_min_seq_ = int(parsed);
            }
        }
        hot_per_layer_ = model_.config().expert_count;
    } else {
        if (!tok_.load_from_gguf(model_dir, err)) return false;
        lt.mark("tokenizer");
        GgufOpenOptions options;
        if (!exl3_dir.empty())
            options.rope_config_path = (std::filesystem::path(exl3_dir) / "config.json").string();
        if (!model_.open(model_dir, err, options)) return false;
    }
    if (!native_head_path.empty()) {
        std::error_code ec;
        native_head_path_ = std::filesystem::weakly_canonical(native_head_path, ec).string();
        if (native_head_path_.empty()) native_head_path_ = native_head_path;
        if (!native_head_.open_output_head(native_head_path, model_, tok_.vocab_size(), err)) return false;
    }
    double gguf_mib = 0.0;
    for (const auto& sh : model_.shards()) gguf_mib += sh.size / kMiB;
    lt.mark("gguf_open", gguf_mib);
    if (direct_load_) init_gguf_direct_readers();

    const auto& cfg = model_.config();
    const ModelGeometry geometry(cfg);
    const int H = geometry.hidden();
    const int FFN = geometry.expert_hidden();
    const int hc = geometry.hc_streams();
    const int hc_dim = geometry.hc_width();
    const int n_layers = static_cast<int>(cfg.block_count);
    const bool gguf35 = gguf35_geometry(cfg);
    prefill_wmma_ = exl3_dir.empty() ? PrefillWmma::from_env(bool(mix_), gguf35) : PrefillWmma{};
    gdn_width_ = static_cast<int>(cfg.gdn_qkv_width());

    if (!exl3_dir.empty()) {
        exl3_ = std::make_unique<Exl3Checkpoint>();
        if (!exl3_->open(exl3_dir, err)) return false;
        if (!rt_.has_helper() || H != 2560 || n_layers != 48 || cfg.expert_count != 512 ||
            cfg.expert_used_count != 10 || FFN != 640 || hc != 4 || tok_.vocab_size() != 248320) {
            err = "EXL3 requires the Qwen3.8 Flash Next GGUF and both GPUs";
            return false;
        }
        std::error_code ec;
        exl3_dir_ = std::filesystem::weakly_canonical(exl3_dir, ec).string();
        if (exl3_dir_.empty()) exl3_dir_ = exl3_dir;
        bool has_ng8 = false;
        for (const auto& e : std::filesystem::directory_iterator(exl3_dir_, ec))
            has_ng8 |= PleNg8::is_shard(e.path());
        if (ec) { err = "Could not list EXL3 directory"; return false; }
        const char* source = std::getenv("UKA_PLE_SOURCE");
        if (has_ng8 && (!source || std::string_view(source) != "gguf")) {
            if (cfg.ple_ngram_size != 3 || cfg.ple_heads_per_ngram != 8 ||
                cfg.ple_embd_len != PleNg8::dim || cfg.ple_eos_token_id != 248044 ||
                !geometry.is_ple_layer(1)) {
                err = "NG8 PLE requires Qwen3.8 Flash Next layer-1 PLE geometry";
                return false;
            }
            PleNg8Options options;
            if (!PleNg8Options::from_env(options, err)) return false;
            ple_ng8_ = std::make_unique<PleNg8>();
            if (!ple_ng8_->open(exl3_dir_, options, err)) return false;
            std::fprintf(stderr, "[uka] Native EXL3 NG8 PLE (%s)\n", ple_ng8_->backend_name());
        }
        if (direct_load_) init_exl3_direct_readers();
        else {
            try {
                prefetch = std::jthread(prefetch_exl3, std::cref(*exl3_));
            } catch (const std::system_error&) {
                // A host without an available worker can still use demand paging.
            }
        }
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

    // Nothing in layer upload consumes the PLE table. Keep this owner
    // inside load() so all early returns join before the shard or destination
    // can be released. Only the main thread updates the error and hash list.
    bool ple_complete = true;
    std::jthread ple_read;
    if (!mix_ && !ple_ng8_) {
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
            const bool buffered = exl3_ || (gguf35 && hot_per_layer_ >= geometry.experts() && !direct_load_);
            const int fd = buffered ? model_.shards().at(ple_t->shard_idx).fd : -1;
            auto fill = [this, ple_t, fd, nt, copied, ple_t0, &ple_complete] {
                if (!copied) {
                    // GGUF mappings are MADV_RANDOM for sparse tensor lookups.
                    // A resident PLE copy consumes the whole range. Read
                    // large consecutive chunks from the original open shard.
                    std::atomic<bool> failed{false};
                    const size_t slice = (ple_t->nbytes + size_t(nt) - 1) / size_t(nt);
                    std::vector<std::thread> ple_workers;
                    ple_workers.reserve(nt);
                    for (int i = 0; i < nt; ++i) {
                        const size_t off = size_t(i) * slice;
                        if (off >= ple_t->nbytes) break;
                        const size_t len = std::min(slice, ple_t->nbytes - off);
                        ple_workers.emplace_back([this, ple_t, off, len, fd, &failed] {
                            auto* dst = const_cast<uint8_t*>(ple_table_host_) + off;
                            if (fd < 0)
                                std::memcpy(dst, ple_t->ptr + off, len);
                            else if (!DirectReader::read_buffered(fd, dst, ple_t->data_offset + off, len))
                                failed.store(true, std::memory_order_relaxed);
                        });
                    }
                    for (auto& w : ple_workers) w.join();
                    if (failed.load(std::memory_order_relaxed)) {
                        ple_complete = false;
                        return;
                    }
                }
                // Release the page-cache pages the copy just faulted in.
                ::madvise(const_cast<uint8_t*>(ple_t->ptr), ple_t->nbytes, MADV_DONTNEED);
                std::fprintf(stderr, "[uka] PLE table resident in host RAM (%.2f GiB, %s in %.1fs; UKA_PLE_RAM_COPY=0 to disable)\n",
                             ple_t->nbytes / (1024.0 * 1024.0 * 1024.0), copied ? "O_DIRECT" : "copied",
                             std::chrono::duration<double>(std::chrono::steady_clock::now() - ple_t0).count());
                std::fflush(stderr);
            };
            if (!direct_load_ && fd >= 0) {
                ple_read = std::jthread(fill);
            } else {
                fill();
                if (!ple_complete) {
                    err = "Could not read the complete PLE table from the GGUF shard";
                    return false;
                }
            }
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
        lt.mark(ple_read.joinable() ? "ple_start" : "ple_copy", ple_t->nbytes / kMiB);
    }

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
    kvoff_layers_.clear();
    kvoff_layers_.resize(n_layers);
    twx_code_cache_.assign(n_layers, nullptr);
    twx_helper_keys_.assign(n_layers, nullptr);
    twx_mean_cache_.assign(n_layers, nullptr);
    // Placement input: UKA_HOT_PROFILE override, else the frozen committed
    // fixture (never the mutable learned file or the legacy qwen38_hot.bin).
    // Learned counts are written to profile_save_path_ instead.
    const char* pp = std::getenv("UKA_HOT_PROFILE");
    if (mix_) {
        expert_counts_.assign(size_t(n_layers) * cfg.expert_count, 0);
        profile_path_.clear();
        profile_sha256_.clear();
        profile_save_path_.clear();
    } else {
        load_hot_profile(resolve_placement_profile(
            (pp && pp[0]) ? pp : nullptr,
            std::filesystem::current_path().string()));
        profile_save_path_ = kLearnedProfilePath;
    }
    if (!mix_ && legacy_profile_shadowed(profile_path_)) {
        std::fprintf(stderr,
                     "[uka] WARNING: legacy %s exists but is no longer read; "
                     "placement uses %s (override: UKA_HOT_PROFILE)\n",
                     kLegacyProfilePath, profile_path_.c_str());
    }

    std::fprintf(stderr, "[uka] Uploading %d layers to R9700 VRAM (hot_experts/layer=%d, kv=%s)...\n",
                 n_layers, hot_per_layer_, kv_int8_ ? "INT8" : "FP16");
    std::fflush(stderr);
    const auto t_upload_start = std::chrono::steady_clock::now();

    // With a full budget the placement code below assigns a VRAM slot
    // to every expert, even with a profile. Only cold routes need an
    // 8060S mapping. The load hash already covers the resident copies.
    const int n_exp_cfg = geometry.experts();
    const int n_hot_uniform = std::min<int>(std::max<int>(0, hot_per_layer_), n_exp_cfg);
    const bool register_uma = !mix_ && !exl3_ && rt_.has_helper() && n_hot_uniform < n_exp_cfg;
    const size_t n_shards = model_.shards().size();
    std::vector<uint64_t> min_off(n_shards, UINT64_MAX);
    std::vector<uint64_t> max_end(n_shards, 0);
    size_t uma_reg_bytes = 0;
    if (register_uma) {
        for (const auto& [name, t] : model_.tensors()) {
            if (name.find("_exps.weight") != std::string::npos) {
                min_off[t.shard_idx] = std::min(min_off[t.shard_idx], t.data_offset);
                max_end[t.shard_idx] = std::max(max_end[t.shard_idx], t.data_offset + t.nbytes);
            }
        }
    }

    // Compute per-layer hot-expert allocation:
    //   Default: Latency-Aware Non-Uniform Placement (optimizing critical-path E[max(T_R9700, T_8060S)]
    //   across all 48 layers within the exact same total VRAM slot budget = n_layers * hot_per_layer_).
    //   Falls back to uniform if --hot-uniform is passed or profile has no observations yet.
    std::vector<int> layer_n_hot(n_layers, n_hot_uniform);
    if (!hot_uniform && n_hot_uniform > 0 && n_hot_uniform < n_exp_cfg) {
        uint64_t total_obs = 0;
        for (uint64_t c : expert_counts_) total_obs += c;
        if (total_obs > 0) {
            const int K = geometry.experts_per_token(); // 10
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
    // MIX1 packs bounded runs of complete expert matrices.
    size_t max_stage_bytes = mix_ ? size_t(64) << 20 : 0;
    for (int l = 0; l < n_layers; ++l) {
        const int nh = layer_n_hot[l];
        if (mix_ || exl3_ || nh <= 0) continue;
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

    // 8060S UMA registration threads, one per chunk.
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
        lw.is_qsa = ((l + 1) % geometry.qsa_interval() == 0);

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
            const bool has_indexer_tensor = mix_
                ? ((twx_enabled_ || kv_offload_ || kv_fp16_index_env_enabled()) &&
                   mix_->reader->find_entry("model.language_model.layers." + std::to_string(l) +
                                           ".self_attn.indexer.index_qk_proj.weight") != nullptr)
                : model_.find(pfx + "indexer.q_proj.weight") != nullptr;
            if (has_indexer_tensor) {
                const bool split_indexer = !mix_ && !exl3_;
                if (!upload_tensor(pfx + "indexer.q_proj.weight", lw.idx_q_proj, err) ||
                    (split_indexer && !upload_tensor(pfx + "indexer.k_proj.weight", lw.idx_k_proj, err)) ||
                    !upload_tensor(pfx + "indexer.q_norm.weight", lw.idx_q_norm, err) ||
                    !upload_tensor(pfx + "indexer.k_norm.weight", lw.idx_k_norm, err)) {
                    for (auto& th : uma_threads) if (th.joinable()) th.join();
                    cleanup_load_tmp();
                    return false;
                }
                const size_t idx_k_elems = size_t((max_seq_ + 3) / 4) * cfg.indexer_key_length;
                const size_t twx_elems = size_t((max_seq_ + 3) / 4) * 64;
                auto alloc_twx = [&]() {
                    if (!twx_enabled_) return true;
                    auto& storage = twx_helper_ ? twx_helper_allocs_ : vram_allocs_;
                    if (twx_helper_ && !gpu_status(hipSetDevice(rt_.helper().id), err)) return false;
                    const bool ok = alloc_vram(twx_code_cache_[l], twx_elems, storage, err) &&
                                    alloc_vram(twx_mean_cache_[l], idx_k_elems, storage, err) &&
                                    (!twx_helper_ || alloc_vram(twx_helper_keys_[l], idx_k_elems, storage, err));
                    if (twx_helper_ && !gpu_status(hipSetDevice(rt_.primary().id), err)) return false;
                    return ok;
                };
                if (!alloc_vram(idx_k_cache_[l], idx_k_elems, vram_allocs_, err) || !alloc_twx()) {
                    for (auto& th : uma_threads) if (th.joinable()) th.join();
                    cleanup_load_tmp();
                    return false;
                }
                lw.has_indexer = true;
                if (twx_enabled_ && std::getenv("UKA_TWX_RECALL"))
                    std::fprintf(stderr, "[uka] Twindex indexer weights loaded for layer %d\n", l);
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
            } else if (kv_offload_) {
                if (!alloc_kvoffload_layer(l, err)) {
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

        if (geometry.is_ple_layer(static_cast<uint32_t>(l))) {
            if (ple_hist_dev_) {
                err = "multiple PLE layers are not supported: ple_hist_dev_ is a single shared history buffer";
                for (auto& th : uma_threads) if (th.joinable()) th.join();
                cleanup_load_tmp();
                return false;
            }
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

        if (mix_) {
            if (!upload_mix_experts(l, stage_buf, ev_stage, max_stage_bytes, err)) {
                hipStreamSynchronize(rt_.primary_xfer_stream());
                cleanup_load_tmp();
                return false;
            }
            continue;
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
        if (layer_n_hot[l] < n_exp_cfg) {
            lw.cold_gate_base = tg->ptr;
            lw.cold_up_base   = tu->ptr;
            lw.cold_down_base = td->ptr;
        }

        lw.hot_slot.assign(cfg.expert_count, -1);
        const int n_hot = layer_n_hot[l];
        if (n_hot > 0) {
            std::vector<int> order(cfg.expert_count);
            std::iota(order.begin(), order.end(), 0);
            const uint64_t* lcounts = expert_counts_.data() + size_t(l) * cfg.expert_count;
            if (n_hot < geometry.experts()) {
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
                auto copy_range = [&](uint8_t* dst, const GgufTensor* t, size_t stride, int start, int end) {
                    const size_t off = size_t(start) * stride;
                    const size_t len = size_t(end - start) * stride;
                    const int fd = model_.shards()[t->shard_idx].fd;
                    if (fd < 0 || !DirectReader::read_buffered(fd, dst + off, t->data_offset + off, len))
                        std::memcpy(dst + off, t->ptr + off, len);
                };
                auto gcopy = [this](uint8_t* d, const uint8_t* s, size_t n) {
                    if (!src_direct_copy(d, s, n)) std::memcpy(d, s, n);
                };
                std::vector<std::thread> workers;
                workers.reserve(nt);
                for (int tid = 0; tid < nt; ++tid) {
                    const int s0 = (n_hot * tid) / nt;
                    const int s1 = (n_hot * (tid + 1)) / nt;
                    workers.emplace_back([&, s0, s1, dst_g, dst_u, dst_d]() {
                        // With every expert resident, slot order is file order.
                        // Batch each worker's reads across consecutive experts.
                        if (gguf35 && n_hot == n_exp_cfg && !direct_load_) {
                            copy_range(dst_g, tg, lw.exp_gate_stride, s0, s1);
                            copy_range(dst_u, tu, lw.exp_up_stride, s0, s1);
                            copy_range(dst_d, td, lw.exp_down_stride, s0, s1);
                            return;
                        }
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
    if (prefetch.joinable()) {
        prefetch.request_stop();
        prefetch.join();
    }
    lt.mark("layer_upload", (lt_io_bytes_ - lt_b_layers) / kMiB);
    if (ple_read.joinable()) {
        ple_read.join();
        if (!ple_complete) {
            err = "Could not read the complete PLE table from the GGUF shard";
            return false;
        }
        lt.mark("ple_wait");
    }

    // Registration starts after the last upload to avoid pin contention.
    if (register_uma) {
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
            const bool grouped_shape = kernels::supports_grouped_routed_moe(
                lw0.exp_gate_type, lw0.exp_up_type, lw0.exp_down_type, H, FFN, cfg.expert_used_count, n_exp_cfg);
            if (layer_n_hot[l] != n_exp_cfg || (!grouped_shape && !(stage1_ok && down_ok))) {
                supported = false;
            }
        }
        device_moe_decode_ = supported;
        if (device_moe_decode_ && !mix_) {
            std::fprintf(stderr, "[uka] device-dispatched all-hot MoE decode enabled (UKA_DEVICE_MOE=0 disables)\n");
        }
    }

    const char* sparse_env = std::getenv("UKA_QSA_SPARSE");
    decode_index_enabled_ = (kv_int8_ || twx_enabled_ || kv_offload_ || kv_fp16_index_env_enabled()) &&
        unsigned(max_seq_) > cfg.indexer_top_k &&
        (!sparse_env || sparse_env[0] != '0') && cfg.indexer_key_length == 128 &&
        cfg.indexer_head_count == 4 && std::any_of(layers_.begin(), layers_.end(),
            [](const auto& layer) { return layer.has_indexer; });
    if (decode_index_enabled_ &&
        (!alloc_vram(d_idx_raw_, 4 * 128, vram_allocs_, err) ||
         ((twx_enabled_ || (mix_ && (kv_offload_ || kv_fp16_index_env_enabled()))) &&
          !alloc_vram(d_idx_fused_, 5 * 128, vram_allocs_, err)) ||
         !alloc_vram(d_idx_query_, 4 * 128, vram_allocs_, err) ||
         (twx_enabled_ && (!alloc_vram(d_twx_query_, 4 * 64, vram_allocs_, err) ||
           !alloc_vram(d_twx_candidate_scores_, 256, vram_allocs_, err) ||
           !alloc_vram(d_twx_candidates_, 256, vram_allocs_, err) ||
           !alloc_vram(d_idx_exact_scores_, (max_seq_ + 31) / 32, vram_allocs_, err) ||
           !alloc_vram(d_idx_exact_tiles_, kernels::kMaxSparseTiles, vram_allocs_, err))) ||
         !alloc_vram(d_idx_scores_, (max_seq_ + 31) / 32, vram_allocs_, err) ||
         (!kv_offload_ && !alloc_vram(d_idx_tiles_, kernels::kMaxSparseTiles, vram_allocs_, err)))) return false;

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
        // Offload uses a single primary allocation matching the UMA exchange.
        (!kv_offload_ && (
            !alloc_vram(d_q_full_, cfg.head_count * 2 * cfg.key_length, vram_allocs_, err) ||
            !alloc_vram(d_q_fp16_, cfg.head_count * cfg.key_length, vram_allocs_, err) ||
            !alloc_vram(d_k_raw_, cfg.head_count_kv * cfg.key_length, vram_allocs_, err) ||
            !alloc_vram(d_v_raw_, cfg.head_count_kv * cfg.value_length, vram_allocs_, err))) ||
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
        !alloc_vram(d_router_history_, size_t(n_layers) * 16, vram_allocs_, err) ||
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
        !alloc_vram(d_argmax_parts_, kernels::kArgmaxPartials, vram_allocs_, err) ||
        !alloc_vram(d_logits_, tok_.vocab_size(), vram_allocs_, err) ||
        !alloc_vram(d_tok_hist_, tok_.vocab_size(), vram_allocs_, err) ||
        !alloc_vram(d_pen_logits_, tok_.vocab_size(), vram_allocs_, err) ||
        !alloc_vram(d_hist_ops_, size_t(2) * kHistOpCap, vram_allocs_, err)) {
        return false;
    }

    if (mix_) {
        device_moe_decode_ = true;
        bool batch_routes = max_seq_ >= 4 * kMixPrefillRows && max_seq_ <= 65536 &&
                            !kv_int8_ && !std::getenv("UKA_BATCH_SERIAL");
        if (twx_enabled_ && batch_routes) {
            // Respect both the placement budget and current device headroom.
            // Never move KV or Twindex to make room for optional batching.
            const auto bytes = mix_route_bundle_bytes(cfg, kMixPrefillRows);
            size_t free = 0, total = 0;
            batch_routes = prefill_wmma_.mix && !twx_helper_ && !mtp_weight_bytes &&
                           hipMemGetInfo(&free, &total) == hipSuccess &&
                           mix_route_bundle_fits(bytes, tok_.vocab_size(), mix_head_available, free);
            if (batch_routes) mix_head_available -= bytes;
        }
        if (!mix_->init(prefill_wmma_, std::max({hc_dim, int(cfg.ssm_inner_size), int(cfg.head_count * cfg.value_length)}),
                        H, FFN, cfg.expert_used_count, cfg.expert_count, kMixPrefillRows,
                        batch_routes, vram_allocs_, err) ||
            !alloc_vram(exl3_qk_, size_t(2) * cfg.ssm_inner_size, vram_allocs_, err) ||
            (!ple_hist_dev_ && !alloc_vram(ple_hist_dev_, size_t(hc_dim) * 9, vram_allocs_, err)))
            return false;
        const char* sparse_prefill = std::getenv("UKA_PREFILL_SPARSE_QSA");
        twx_sparse_prefill_ = twx_enabled_ && decode_index_enabled_ && mix_->use_prefill_wmma() &&
            max_seq_ > twx_min_seq_ && (!sparse_prefill || sparse_prefill[0] != '0');
        mix_->reader.reset();
    } else if (device_moe_decode_) {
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
        const int k = geometry.experts_per_token();
        if (!gpu_dispatch || std::strcmp(gpu_dispatch, "0") != 0) {
            s_m1_cold_count_ = static_cast<int*>(take(sizeof(int)));
            s_m1_router_history_ = static_cast<int32_t*>(take(size_t(n_layers) * k * sizeof(int32_t)));
            s_m1_graph_phase_ = static_cast<uint32_t*>(take(sizeof(uint32_t)));
            *s_m1_graph_phase_ = 0;
            if (!alloc_vram(d_m1_hot_, k, vram_allocs_, err) ||
                !alloc_vram(d_m1_hot_w_, k, vram_allocs_, err) ||
                !alloc_vram(d_m1_hot_count_, 2, vram_allocs_, err)) return false;
        }
        for (auto& lw : layers_) {
            if (lw.m1_experts && lw.m1_hot_slot) continue;
            if (!alloc_vram(lw.m1_experts, n_exp_cfg, vram_allocs_, err) ||
                !alloc_vram(lw.m1_hot_slot, n_exp_cfg, vram_allocs_, err) ||
                !exl3_status(hipMemcpy(lw.m1_experts, lw.exl3_experts.data(),
                    size_t(n_exp_cfg) * sizeof(Exl3Expert), hipMemcpyHostToDevice), err) ||
                !exl3_status(hipMemcpy(lw.m1_hot_slot, lw.hot_slot.data(),
                    size_t(n_exp_cfg) * sizeof(int32_t), hipMemcpyHostToDevice), err)) return false;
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
        if (!exl3_status(exl3_moe_reserve2(reserve), err)) return false;
        if (rt_.has_helper()) {
            if (!exl3_status(hipSetDevice(rt_.helper().id), err)) return false;
            exl3_moe_reserve(reserve);
            const auto status = exl3_moe_reserve2(reserve);
            const auto restore = hipSetDevice(rt_.primary().id);
            if (!exl3_status(status, err) || !exl3_status(restore, err)) return false;
        }
    }
    // Pre-reserve the fused LM-head partial workspace BEFORE HIP graph
    // capture so no hipMalloc can run inside a capture (the pointer is baked
    // into captured kernel args).
    lmhead_ws_ready_ = kernels::reserve_lmhead_argmax_ws(
        static_cast<int>(tok_.vocab_size()), kMaxVerifyT);
    // Single-Sequence Checkpoint Cache RAM budgets (0 MiB or 0 slots disables saves)
    configure_prefix_checkpoint_store_from_env();
    if (!init_kvoffload_runtime(err)) return false;
    if (mix_ && w_output_.type == TensorType::MIX1 && mix_head_available &&
        !mix_->index_head(*static_cast<const mix::Runtime::Projection*>(w_output_.ptr), tok_.vocab_size(),
                          mix_head_available, rt_.primary_stream(), vram_allocs_, err))
        return false;
    lt.mark("reserve");
    reset_state();
    lt.mark("reset_state");
    build_graphs();
    lt.mark("build_graphs");
    if (!check_mix(err)) return false;
    if (direct_load_) {
        // Direct reads bypass the page cache; drop the few stray buffered
        // pages (un-aligned head/tail, headers) so they don't linger.
        for (const auto& sh : model_.shards()) file_evict(sh.path);
        if (exl3_) {
            std::error_code ec;
            for (const auto& e : std::filesystem::directory_iterator(exl3_dir_, ec))
                if (!PleNg8::is_shard(e.path())) file_evict(e.path().string());
        }
        lt.mark("post_evict");
    }
    if (load_hash_) {
        hipSetDevice(rt_.primary().id);
        hipDeviceSynchronize();
        hash_loaded_weights();
    }
    // uka-hcp v3.3 contract lane (UKA_HCP=auto|dispatch|probe|off). It only
    // re-keys the plan and validates the state transaction; it never changes
    // arithmetic, and a fault disables it for the rest of the session.
    {
        const char* env = std::getenv("UKA_HCP");
        bool ok = true;
        const auto mode = nano::hcp::parse_mode(env ? std::string_view(env) : std::string_view("off"), ok);
        if (!ok)
            std::fprintf(stderr, "[uka-hcp] unknown UKA_HCP=%s; keeping off\n", env);
        const auto& cfg = model_.config();
        const auto packing = !exl3_dir_.empty() ? engine::hcp::Packing::Exl3
                              : mix_            ? engine::hcp::Packing::Mad1Iqr
                                                : engine::hcp::Packing::None;
        hcp_ = std::make_shared<engine::hcp::Adapter>(
            ok ? mode : nano::hcp::Mode::Off,
            packing == engine::hcp::Packing::Exl3 ? engine::hcp::Model::Exl3Int8
                                                  : engine::hcp::Model::MXFP4,
            packing, cfg.block_count, cfg.embedding_length, cfg.expert_ffn_length,
            kv_offload_ ? uint32_t(kvoff_layers_.size()) : 0u, uint64_t(max_seq_),
            rt_.primary().id >= 0, rt_.has_helper());
        // Prove every packed matrix uploaded above, then seal the layout. A
        // single illegal view disables the lane instead of mis-accounting it.
        for (size_t i = 0; i < hcp_proofs_.size(); ++i) {
            const auto& p = hcp_proofs_[i];
            hcp_->check_packed({p.rows, p.cols, p.rate, p.bytes, p.header}, int64_t(i) + 1,
                               engine::hcp::Device::R9700);
        }
        hcp_->finish_layout();
        if (mode != nano::hcp::Mode::Off || !ok)
            std::fprintf(stderr, "[uka-hcp] %s\n", hcp_->summary().c_str());
    }
    std::fprintf(stderr, "[uka] Model ready (HIP Graphs: %s).\n", graphs_ready_ ? "ON" : "OFF");
    load_guard.release();
    return true;
}

bool UkaEngine::load_vision(const std::string& mmproj_gguf_path, std::string& err) {
    vision_.set_image_options({.max_tokens = max_seq_});
    return vision_.load(mmproj_gguf_path, rt_.primary().id, err);
}

} // namespace uka
