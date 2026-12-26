#include "engine_internal.hpp"
#include "uka/kernels.hpp"
#include "uka/prefill_kernels.hpp"
#include "uka/qwen4_kernels.hpp"

#include <algorithm>
#include <cstring>

namespace uka {

using namespace engine_detail;

namespace {
constexpr uint32_t kKvoffScratchSlots = 16; // matches UkaEngine::kMaxVerifyT

struct alignas(256) TwxExchange {
    static constexpr int capacity = 257; // 1024 tokens starting inside a pooled row
    __half keys[capacity * 128];
    float means[capacity * 128];
    __half codes[capacity * 64];
    alignas(256) __half query[4 * 128];
    float proj[4 * 64];
    int32_t ids[256];
};

size_t kvoff_align(size_t x) {
    return (x + 255) & ~size_t(255);
}
} // namespace

bool UkaEngine::alloc_kvoffload_layer(int layer, std::string& err) {
    const auto& cfg = model_.config();
    auto entry = std::make_unique<KvOffloadLayer>();
    entry->layout = make_kvoff_layout(cfg.head_count_kv, uint32_t(max_seq_),
                                      cfg.key_length, kKvoffScratchSlots);
    if (!kvoff_layout_disjoint(entry->layout)) {
        err = "internal error: overlapping 8060S KV offload layout";
        return false;
    }
    entry->storage = std::make_unique<SharedBuffer>();
    if (!entry->storage->alloc(entry->layout.total_bytes, err)) {
        err = "8060S UMA KV allocation failed: " + err;
        return false;
    }
    auto* base = static_cast<uint8_t*>(entry->storage->host_ptr);
    entry->k = reinterpret_cast<__half*>(base + entry->layout.k_offset);
    entry->v = reinterpret_cast<__half*>(base + entry->layout.v_offset);
    entry->k_scratch = reinterpret_cast<__half*>(base + entry->layout.k_scratch_offset);
    entry->v_scratch = reinterpret_cast<__half*>(base + entry->layout.v_scratch_offset);
    k_cache_[layer] = entry->k;
    v_cache_[layer] = entry->v;
    kvoff_layers_[layer] = std::move(entry);
    return true;
}

bool UkaEngine::init_kvoffload_runtime(std::string& err) {
    if (!kv_offload_) return true;
    if (!rt_.has_helper()) {
        err = "--kv-offload-8060s requires the integrated 8060S helper GPU";
        return false;
    }
    if (!rt_.helper().arch.starts_with("gfx1151")) {
        err = "--kv-offload-8060s requires a gfx1151 8060S helper, got " + rt_.helper().arch;
        return false;
    }

    const auto& cfg = model_.config();
    const int n_layers = static_cast<int>(cfg.block_count);
    const size_t qfull_bytes = size_t(cfg.head_count) * 2 * cfg.key_length * sizeof(float);
    const size_t qfp16_bytes = size_t(cfg.head_count) * cfg.key_length * sizeof(__half);
    const size_t raw_bytes = size_t(cfg.head_count_kv) * cfg.key_length * sizeof(float);
    const size_t out_bytes = size_t(cfg.head_count) * cfg.value_length * sizeof(float);
    const size_t norm_bytes = size_t(n_layers) * cfg.key_length * sizeof(float);
    const size_t tile_bytes = size_t(kernels::kMaxSparseTiles) * sizeof(int32_t);

    size_t total = 0;
    auto reserve = [&](size_t bytes) {
        const size_t off = kvoff_align(total);
        total = off + kvoff_align(bytes);
        return off;
    };
    const size_t qfull_off = reserve(qfull_bytes);
    const size_t qfp16_off = reserve(qfp16_bytes);
    const size_t kraw_off = reserve(raw_bytes);
    const size_t vraw_off = reserve(raw_bytes);
    const size_t tiles_off = reserve(tile_bytes);
    const size_t out_off = reserve(out_bytes);
    const size_t norms_off = reserve(norm_bytes);
    const size_t pos_off = reserve(sizeof(int32_t));
    if (!kvoff_shared_.alloc(total, err)) {
        err = "8060S KV exchange allocation failed: " + err;
        return false;
    }
    auto* base = static_cast<uint8_t*>(kvoff_shared_.host_ptr);
    kvoff_qfull_ = reinterpret_cast<float*>(base + qfull_off);
    kvoff_qfp16_ = reinterpret_cast<__half*>(base + qfp16_off);
    kvoff_kraw_ = reinterpret_cast<float*>(base + kraw_off);
    kvoff_vraw_ = reinterpret_cast<float*>(base + vraw_off);
    kvoff_attn_out_ = reinterpret_cast<float*>(base + out_off);
    kvoff_k_norms_ = reinterpret_cast<float*>(base + norms_off);
    kvoff_tiles_ = reinterpret_cast<int32_t*>(base + tiles_off);
    kvoff_pos_ = reinterpret_cast<int32_t*>(base + pos_off);

    hipSetDevice(rt_.primary().id);
    // Project directly into the same 256-byte aligned layout on the
    // primary. Only the input prefix through the active IDs is transferred.
    uint8_t* input = nullptr;
    if (!alloc_vram(input, out_off, vram_allocs_, err)) return false;
    d_q_full_ = reinterpret_cast<float*>(input + qfull_off);
    d_q_fp16_ = reinterpret_cast<__half*>(input + qfp16_off);
    d_k_raw_ = reinterpret_cast<float*>(input + kraw_off);
    d_v_raw_ = reinterpret_cast<float*>(input + vraw_off);
    d_idx_tiles_ = reinterpret_cast<int32_t*>(input + tiles_off);
    hipError_t st = hipStreamSynchronize(rt_.primary_stream());
    if (st == hipSuccess) st = hipEventCreateWithFlags(&kvoff_ev_in_, hipEventDisableTiming | hipEventReleaseToSystem);
    if (st != hipSuccess) {
        err = std::string("8060S KV primary event init failed: ") + hipGetErrorString(st);
        return false;
    }
    for (int l = 0; l < n_layers; ++l) {
        if (!kvoff_layers_[l]) continue;
        st = hipMemcpy(kvoff_k_norms_ + size_t(l) * cfg.key_length,
                       layers_[l].attn_k_norm.ptr,
                       size_t(cfg.key_length) * sizeof(float), hipMemcpyDeviceToHost);
        if (st != hipSuccess) {
            err = std::string("8060S KV norm staging failed: ") + hipGetErrorString(st);
            return false;
        }
    }

    if (twx_helper_) {
        if (!twx_exchange_.alloc(sizeof(TwxExchange), err)) return false;
        for (int device : {rt_.primary().id, rt_.helper().id}) {
            void* mapped = nullptr;
            if (!gpu_status(hipSetDevice(device), err)) return false;
            st = hipHostGetDevicePointer(&mapped, twx_exchange_.host_ptr, 0);
            if (!gpu_status(hipSetDevice(rt_.primary().id), err)) return false;
            if (st != hipSuccess || mapped != twx_exchange_.host_ptr || uintptr_t(mapped) % alignof(TwxExchange)) {
                err = "TWX exchange must be aligned and mapped identically on both devices";
                return false;
            }
        }
        if (!gpu_status(hipSetDevice(rt_.helper().id), err)) return false;
        const bool ok = alloc_vram(twx_helper_scores_, std::max(256, (max_seq_ + 31) / 32), twx_helper_allocs_, err) &&
                        alloc_vram(twx_helper_ids_, 256 + kernels::kMaxSparseTiles, twx_helper_allocs_, err);
        if (!gpu_status(hipSetDevice(rt_.primary().id), err) || !ok) return false;
        std::fprintf(stderr, "[uka] TWX local helper: device=%d max_seq=%d\n", rt_.helper().id, max_seq_);
    }

    const size_t part_o_elems = size_t(kernels::kQsaDecodeSplits) * cfg.head_count * cfg.value_length;
    const size_t part_ml_elems = size_t(kernels::kQsaDecodeSplits) * cfg.head_count;
    hipSetDevice(rt_.helper().id);
    st = hipEventCreateWithFlags(&kvoff_ev_out_, hipEventDisableTiming | hipEventReleaseToSystem);
    if (st == hipSuccess) st = hipMalloc(&kvoff_part_o_, part_o_elems * sizeof(float));
    if (st == hipSuccess) st = hipMalloc(&kvoff_part_m_, part_ml_elems * sizeof(float));
    if (st == hipSuccess) st = hipMalloc(&kvoff_part_l_, part_ml_elems * sizeof(float));
    hipSetDevice(rt_.primary().id);
    if (st != hipSuccess) {
        err = std::string("8060S KV helper scratch allocation failed: ") + hipGetErrorString(st);
        return false;
    }

    if (kv_prefetch_enabled()) {
        st = hipStreamCreateWithFlags(&kv_copy_, hipStreamNonBlocking);
        if (st == hipSuccess) st = hipEventCreateWithFlags(&kv_free_, hipEventDisableTiming);
        if (st == hipSuccess) st = hipEventCreateWithFlags(&kv_ready_, hipEventDisableTiming);
        if (st != hipSuccess) {
            err = std::string("KV prefetch initialization failed: ") + hipGetErrorString(st);
            return false;
        }
    }
    size_t committed = 0, scratch = 0;
    int qsa_count = 0;
    for (const auto& layer : kvoff_layers_) {
        if (!layer) continue;
        committed += 2 * layer->layout.committed_bytes;
        scratch += 2 * layer->layout.scratch_bytes;
        ++qsa_count;
    }
    std::fprintf(stderr,
                 "[uka] 8060S KV offload enabled: layers=%d committed=%.2f GiB UMA + speculative scratch=%.2f MiB (slots=%u/layer)\n",
                 qsa_count, committed / (1024.0 * 1024.0 * 1024.0),
                 scratch / (1024.0 * 1024.0), kKvoffScratchSlots);
    return true;
}

// Publish the last reader of the staging buffers before scheduling the
// next layer. Copy each contiguous head separately so HIP can use SDMA.
hipError_t UkaEngine::prefetch_kv(int layer, int rows, int stride, hipStream_t ps) {
    if (!kv_copy_ || !kv_prefix_fits(rows, stride) || !kv_prefix_fits(stride, max_seq_) ||
        !vb_mix_k_stage_ || !vb_mix_v_stage_) return hipErrorInvalidValue;
    auto st = hipEventRecord(kv_free_, ps);
    if (st == hipSuccess) st = hipStreamWaitEvent(kv_copy_, kv_free_, 0);
    const auto& cfg = model_.config();
    const size_t hd = cfg.key_length;
    for (size_t h = 0; st == hipSuccess && h < cfg.head_count_kv; ++h) {
        const size_t dst = h * stride * hd, src = h * max_seq_ * hd;
        const size_t bytes = rows * hd * sizeof(__half);
        st = hipMemcpyAsync(vb_mix_k_stage_ + dst, k_cache_[layer] + src, bytes,
                            hipMemcpyDeviceToDevice, kv_copy_);
        if (st == hipSuccess)
            st = hipMemcpyAsync(vb_mix_v_stage_ + dst, v_cache_[layer] + src, bytes,
                                hipMemcpyDeviceToDevice, kv_copy_);
    }
    if (st == hipSuccess) st = hipEventRecord(kv_ready_, kv_copy_);
    if (st == hipSuccess) ++kv_prefetch_count_;
    return st;
}

void UkaEngine::free_kvoffload() {
    if (rt_.primary().id >= 0) {
        hipSetDevice(rt_.primary().id);
        hipStreamSynchronize(rt_.primary_stream());
        if (kv_copy_) {
            hipStreamSynchronize(kv_copy_);
            hipStreamDestroy(kv_copy_);
            kv_copy_ = nullptr;
            std::fprintf(stderr, "[uka] KV prefetched layers=%llu\n",
                         static_cast<unsigned long long>(kv_prefetch_count_));
            kv_prefetch_count_ = 0;
        }
        if (kv_free_) hipEventDestroy(kv_free_);
        if (kv_ready_) hipEventDestroy(kv_ready_);
        kv_free_ = kv_ready_ = nullptr;
    }
    if (rt_.has_helper()) {
        hipSetDevice(rt_.helper().id);
        hipStreamSynchronize(rt_.helper_stream());
        for (void* p : twx_helper_allocs_) hipFree(p);
        twx_helper_allocs_.clear();
        twx_helper_keys_.clear();
        twx_helper_ids_ = nullptr;
        twx_helper_scores_ = nullptr;
        hipSetDevice(rt_.primary().id);
    }
    if (kvoff_ev_in_) {
        hipEventDestroy(kvoff_ev_in_);
        kvoff_ev_in_ = nullptr;
    }
    if ((kvoff_ev_out_ || kvoff_part_o_ || kvoff_part_m_ || kvoff_part_l_) && rt_.has_helper()) {
        hipSetDevice(rt_.helper().id);
        if (kvoff_ev_out_) {
            hipEventDestroy(kvoff_ev_out_);
            kvoff_ev_out_ = nullptr;
        }
        if (kvoff_part_o_) hipFree(kvoff_part_o_);
        if (kvoff_part_m_) hipFree(kvoff_part_m_);
        if (kvoff_part_l_) hipFree(kvoff_part_l_);
        kvoff_part_o_ = kvoff_part_m_ = kvoff_part_l_ = nullptr;
    }
    if (rt_.primary().id >= 0) hipSetDevice(rt_.primary().id);
    kvoff_layers_.clear();
    twx_exchange_.free();
    twx_helper_ = false;
    kvoff_shared_.free();
    kvoff_qfull_ = nullptr;
    kvoff_qfp16_ = nullptr;
    kvoff_kraw_ = nullptr;
    kvoff_vraw_ = nullptr;
    kvoff_attn_out_ = nullptr;
    kvoff_k_norms_ = nullptr;
    kvoff_tiles_ = nullptr;
    kvoff_pos_ = nullptr;
    kvoff_error_ = hipSuccess;
    kv_offload_ = false;
}

// The primary produces the same rounded rows as the reference, but only
// stages one chunk. Neither GPU ever dereferences the other's private storage.
void UkaEngine::append_twx(int layer, int qi, int first, int rows, hipStream_t ps,
                           const int32_t* position, bool defer) {
    const auto* mean = d_twx_mean_ + size_t(qi) * 128;
    const auto* proj = d_twx_proj_a_ + size_t(qi) * 64 * 128;
    const auto freq = model_.config().rope_params();
    if (!twx_helper_) {
        kernels::launch_qsa_twx_append(idx_k_cache_[layer], twx_mean_cache_[layer], twx_code_cache_[layer],
                                       mean, proj, first, rows, freq, ps, position);
        return;
    }
    if (position) first = cur_pos_ >> 2;
    auto* stage = static_cast<TwxExchange*>(twx_exchange_.host_ptr);
    while (rows > 0 && kvoff_error_ == hipSuccess) {
        const int n = std::min(rows, TwxExchange::capacity);
        kernels::launch_qsa_twx_stage(idx_k_cache_[layer], stage->means, stage->codes,
                                      mean, proj, first, n, freq, ps, position);
        kvoff_error_ = hipMemcpyAsync(stage->keys, idx_k_cache_[layer] + size_t(first) * 128,
                                      size_t(n) * 128 * sizeof(__half), hipMemcpyDeviceToHost, ps);
        if (defer || kvoff_error_ != hipSuccess) return;
        if (!helper_twx(layer, first, n, 0, 0, 0, false, ps)) return;
        first += n;
        rows -= n;
    }
}

bool UkaEngine::helper_twx(int layer, int first, int rows, int tiles, int top_k, int count,
                           bool prefill, hipStream_t ps) {
    if (kvoff_error_ != hipSuccess) return false;
    auto check = [&](hipError_t st) {
        if (st != hipSuccess && kvoff_error_ == hipSuccess) kvoff_error_ = st;
        return st == hipSuccess;
    };
    auto* stage = static_cast<TwxExchange*>(twx_exchange_.host_ptr);
    auto hs = rt_.helper_stream();
    if (!check(hipGetLastError())) return false;
    if (tiles && (!check(hipMemcpyAsync(stage->query, d_idx_query_, sizeof(stage->query), hipMemcpyDeviceToHost, ps)) ||
                  !check(hipMemcpyAsync(stage->proj, d_twx_query_, sizeof(stage->proj), hipMemcpyDeviceToHost, ps))))
        return false;
    if (!check(hipEventRecord(kvoff_ev_in_, ps)) || !check(hipSetDevice(rt_.helper().id))) return false;
    if (check(hipStreamWaitEvent(hs, kvoff_ev_in_, 0))) {
        if (rows) {
            check(hipMemcpyAsync(twx_helper_keys_[layer] + size_t(first) * 128, stage->keys,
                                 size_t(rows) * 128 * sizeof(__half), hipMemcpyHostToDevice, hs));
            check(hipMemcpyAsync(twx_mean_cache_[layer] + size_t(first) * 128, stage->means,
                                 size_t(rows) * 128 * sizeof(float), hipMemcpyHostToDevice, hs));
            check(hipMemcpyAsync(twx_code_cache_[layer] + size_t(first) * 64, stage->codes,
                                 size_t(rows) * 64 * sizeof(__half), hipMemcpyHostToDevice, hs));
        } else {
            kernels::launch_qsa_twx_tile_scores(stage->query, stage->proj, twx_mean_cache_[layer],
                twx_code_cache_[layer], twx_helper_scores_, tiles, nullptr, top_k, hs);
            if (check(hipGetLastError()))
                kernels::launch_qsa_twx_helper_select(twx_helper_scores_, stage->ids, tiles, count, prefill, hs);
            check(hipGetLastError());
        }
    }
    check(hipEventRecord(kvoff_ev_out_, hs));
    if (!check(hipSetDevice(rt_.primary().id)) || kvoff_error_ != hipSuccess ||
        !check(hipStreamWaitEvent(ps, kvoff_ev_out_, 0))) return false;
    return !tiles || check(hipMemcpyAsync(d_twx_candidates_, stage->ids, size_t(count) * sizeof(int32_t),
                                           hipMemcpyHostToDevice, ps));
}

void UkaEngine::record_kvoffload_attention(int layer, int n_head, int n_kv, int head_dim,
                                           int active_tiles, int dynamic_top_k, hipStream_t ps,
                                           int twx_count, int twx_top_k) {
    if (kvoff_error_ != hipSuccess) return;
    auto fail = [&](hipError_t st) {
        if (st != hipSuccess && kvoff_error_ == hipSuccess) kvoff_error_ = st;
    };
    auto& off = *kvoff_layers_[layer];
    const auto& cfg = model_.config();
    auto* stage = static_cast<TwxExchange*>(twx_exchange_.host_ptr);
    if (twx_top_k) {
        fail(hipGetLastError());
        fail(hipMemcpyAsync(stage->query, d_idx_query_, sizeof(stage->query), hipMemcpyDeviceToHost, ps));
        fail(hipMemcpyAsync(stage->proj, d_twx_query_, sizeof(stage->proj), hipMemcpyDeviceToHost, ps));
    }
    const size_t input_bytes = reinterpret_cast<uint8_t*>(kvoff_tiles_) -
        static_cast<uint8_t*>(kvoff_shared_.host_ptr) + size_t(twx_top_k ? 0 : active_tiles) * sizeof(int32_t);
    const size_t out_bytes = size_t(n_head) * head_dim * sizeof(float);
    auto hs = rt_.helper_stream();

    *kvoff_pos_ = cur_pos_;
    fail(hipMemcpyAsync(kvoff_qfull_, d_q_full_, input_bytes, hipMemcpyDeviceToHost, ps));
    fail(hipEventRecord(kvoff_ev_in_, ps));
    if (kvoff_error_ != hipSuccess) return;

    fail(hipSetDevice(rt_.helper().id));
    if (kvoff_error_ != hipSuccess) return;
    fail(hipStreamWaitEvent(hs, kvoff_ev_in_, 0));
    auto* ids = kvoff_tiles_;
    if (twx_top_k && kvoff_error_ == hipSuccess) {
        const size_t row = cur_pos_ >> 2;
        const int tiles = cur_pos_ / 32 + 1;
        auto* keys = twx_helper_keys_[layer];
        auto* means = twx_mean_cache_[layer];
        auto* codes = twx_code_cache_[layer];
        fail(hipMemcpyAsync(keys + row * 128, stage->keys, 128 * sizeof(__half), hipMemcpyHostToDevice, hs));
        fail(hipMemcpyAsync(means + row * 128, stage->means, 128 * sizeof(float), hipMemcpyHostToDevice, hs));
        fail(hipMemcpyAsync(codes + row * 64, stage->codes, 64 * sizeof(__half), hipMemcpyHostToDevice, hs));
        auto* scores = twx_helper_scores_;
        auto* candidates = twx_helper_ids_;
        ids = candidates + 256;
        kernels::launch_qsa_twx_tile_scores(stage->query, stage->proj, means, codes,
                                             scores, tiles, nullptr, twx_top_k, hs);
        fail(hipGetLastError());
        kernels::launch_qsa_twx_helper_select(scores, candidates, tiles, twx_count, false, hs);
        fail(hipGetLastError());
        // Coarse scores are dead after selection. Reuse them for FP16 rescoring.
        kernels::launch_qsa_twx_rescore_candidates(stage->query, keys, candidates, scores, twx_count, hs);
        fail(hipGetLastError());
        kernels::launch_qsa_twx_select_final(scores, candidates, ids, tiles, twx_top_k, twx_count, hs, nullptr);
        fail(hipGetLastError());
    }
    kernels::launch_qsa_k_norm_rope_append(kvoff_kraw_, kvoff_vraw_,
        kvoff_k_norms_ + size_t(layer) * head_dim,
        off.k, off.v, n_kv, head_dim, int(cfg.rope_dim), kvoff_pos_, max_seq_,
        cfg.rope_params(), cfg.rms_eps, hs);
    fail(hipGetLastError());
    if (active_tiles > 0) {
        kernels::launch_qsa_decode_attn_gated_sparse(kvoff_qfp16_, kvoff_qfull_, off.k, off.v,
            kvoff_part_o_, kvoff_part_m_, kvoff_part_l_, kvoff_attn_out_,
            n_head, n_kv, head_dim, kvoff_pos_, max_seq_, 1.0f / std::sqrt(float(head_dim)), hs,
            ids, active_tiles, dynamic_top_k);
    } else {
        kernels::launch_qsa_decode_attn_gated(kvoff_qfp16_, kvoff_qfull_, off.k, off.v,
            kvoff_part_o_, kvoff_part_m_, kvoff_part_l_, kvoff_attn_out_,
            n_head, n_kv, head_dim, kvoff_pos_, max_seq_, 1.0f / std::sqrt(float(head_dim)), hs);
    }
    fail(hipGetLastError());
    fail(hipEventRecord(kvoff_ev_out_, hs));
    hipSetDevice(rt_.primary().id);
    fail(hipStreamWaitEvent(ps, kvoff_ev_out_, 0));
    fail(hipMemcpyAsync(d_attn_out_, kvoff_attn_out_, out_bytes, hipMemcpyHostToDevice, ps));
}

} // namespace uka
