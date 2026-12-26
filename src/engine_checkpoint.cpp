#include "engine_internal.hpp"
#include "uka/reasoning.hpp"
#include "uka/env_flags.hpp"
#include "uka/dfly2_export.hpp"
#include "uka/kernels.hpp"
#include "uka/prefill_kernels.hpp"
#include "uka/qwen4_kernels.hpp"
#include "uka/quant.hpp"

#include <algorithm>
#include <chrono>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <thread>
#include <unistd.h>

namespace uka {

using namespace engine_detail;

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

bool UkaEngine::prepare_prefix_cache_identity(std::string& err) {
    if (!ckpt_identity_.empty()) return true;
    if (ckpt_identity_prepare_attempted_) {
        err = ckpt_identity_error_;
        return false;
    }
    ckpt_identity_prepare_attempted_ = true;
    auto fail = [&](const std::string& message) {
        err = message;
        ckpt_identity_error_ = message;
        return false;
    };

    std::vector<std::string> files{"/proc/self/exe"};
    for (const auto& shard : model_.shards()) files.push_back(shard.path);
    if (!native_head_path_.empty()) files.push_back(native_head_path_);
    if (exl3_) {
        std::error_code ec;
        std::vector<std::string> shards;
        for (std::filesystem::directory_iterator it(exl3_dir_, ec), end;
             !ec && it != end; it.increment(ec)) {
            if (!ple_ng8_ && PleNg8::is_shard(it->path())) continue;
            if (it->path().extension() == ".safetensors" || it->path().extension() == ".json")
                shards.push_back(it->path().string());
        }
        if (ec || shards.empty())
            return fail("could not identify EXL3 files for prefix checkpoints");
        std::sort(shards.begin(), shards.end());
        files.insert(files.end(), shards.begin(), shards.end());
    }
    if (!ckpt_dflash_file_.empty()) files.push_back(ckpt_dflash_file_);
    int runtime_version = 0;
    if (hipRuntimeGetVersion(&runtime_version) != hipSuccess)
        return fail("could not query HIP runtime version for prefix checkpoints");

    std::string quant_identity = exl3_ ? exl3_->quant_identity() : "gguf";
    if (quant_identity.empty()) quant_identity = "unavailable";
    std::string config = std::to_string(runtime_version) + "/" +
        rt_.primary().arch + "/" + (rt_.has_helper() ? rt_.helper().arch : "") + "/" +
        std::to_string(max_seq_) + "/" + std::to_string(kv_int8_) + "/" +
        std::to_string(ckpt_placement_) + "/" + std::to_string(bool(exl3_)) + "/" +
        std::to_string(dflash2_.is_loaded()) + "/" + std::to_string(ban_penalty_) +
        "/native-head:" + std::to_string(!native_head_path_.empty()) +
        "/exl3-quant:" + std::to_string(quant_identity.size()) + ":" + quant_identity +
        ple_checkpoint_tag(ple_ng8_.get(), ple_table_type_ == TensorType::Q8_0);
    if (mtp_.is_loaded()) {
        files.push_back(mtp_.checkpoint_path());
        config += "/mtp-kv:1";
    }
    config += this->config().rope_tag();
    config += "/template:" + std::string(reasoning::qwen(this->config().block_count, this->config().expert_count).version);
    config += prefill_wmma_.checkpoint_tag();
    if (prefill_wmma_.mix) config += "/mix-gdn-wy:1";
    append_mix_identity(files, config, mix_path_, ple_path_);
    if (twx_enabled_) {
        if (twx_sparse_prefill_) config += "/prefill-sparse-qsa:1024-64-144";
        if (!twx_path_.empty()) files.push_back(twx_path_);
        config += "/twx:1"
            ":m" + std::to_string(twx_m_blocks_) +
            ":minseq" + std::to_string(twx_min_seq_) +
            ":code-fp16" +
            ":p" + std::to_string(twx_model_ ? twx_model_->proj() : 0) +
            ":r" + std::to_string(twx_model_ ? twx_model_->rot() : 0) +
            ":f" + std::to_string(twx_model_ ? twx_model_->flags() : 0);
    }
    if (!h_ban_mask_.empty())
        config.append(reinterpret_cast<const char*>(h_ban_mask_.data()), h_ban_mask_.size());
    std::vector<std::string_view> settings;
    for (char** env = ::environ; *env; ++env) {
        std::string_view setting(*env);
        if (PrefillWmma::is_setting(setting) || setting.starts_with("UKA_PREFILL_SPARSE_QSA=")) continue;
        if (setting.starts_with("UKA_PLE_BACKEND=") || setting.starts_with("UKA_PLE_CACHE_GIB=") ||
            setting.starts_with("UKA_PLE_SOURCE=")) continue;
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

    CheckpointIdentityOptions options;
    options.use_cache = true;
    options.progress = true;
    options.cache_dir = default_checkpoint_identity_cache_dir();
    CheckpointIdentityStats stats;
    const auto start = std::chrono::steady_clock::now();
    ckpt_identity_ = checkpoint_identity(files, config, options, &stats);
    if (ckpt_identity_.empty())
        return fail("could not hash model/executable prefix-checkpoint identity inputs");
    const double ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
    constexpr double gib = 1024.0 * 1024.0 * 1024.0;
    std::fprintf(stderr,
                 "[uka] checkpoint identity ready in %.1f ms (%llu files, %llu cache hits, %.2f GiB hashed)\n",
                 ms, static_cast<unsigned long long>(stats.files),
                 static_cast<unsigned long long>(stats.cache_hits), stats.bytes_hashed / gib);
    return true;
}

bool UkaEngine::checkpoint_identity_ready() const {
    return !ckpt_identity_.empty();
}

bool UkaEngine::ensure_prefix_cache_identity(std::string& err) {
    if (!ckpt_identity_.empty()) return true;
    err = ckpt_identity_prepare_attempted_ && !ckpt_identity_error_.empty()
        ? ckpt_identity_error_
        : "prefix checkpoint identity was not prepared during startup";
    return false;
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
    if (dfly2_ckpt_.loaded || dfly2_exporter_) {
        std::fprintf(stderr, "[uka] Disk checkpoints unavailable with DFly2\n");
        return;
    }

    std::string identity_err;
    if (!prepare_prefix_cache_identity(identity_err)) {
        std::fprintf(stderr, "[uka] Disk checkpoints unavailable: %s\n", identity_err.c_str());
        return;
    }
    ckpt_disk_enabled_ = ckpt_disk_.open(dir, gb << 30, ckpt_identity_, max_seq_);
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
    return sampling_.plain_argmax();
}

int UkaEngine::prefill_checkpoint_alignment() const {
    if (exl3_) return 512;
    return (max_seq_ <= 65536) ? 4096 : 1024;
}

bool UkaEngine::prefill_branch_points_supported() const {
    return mix_ != nullptr;
}

void UkaEngine::maybe_save_aligned_prefill_checkpoint(int abs_end_pos, bool had_vision,
                                                       int fixed_prefix_pos, int branch_pos, int stable_end) {
    static const bool enabled = []() {
        const char* e = std::getenv("UKA_CKPT_AUTOSAVE");
        const char* p = std::getenv("UKA_PREFIX_CHECKPOINT");
        return (e && e[0] == '1') || (p && p[0] == '1');
    }();
    if (!enabled && !ckpt_disk_enabled_) return;
    if (fixed_prefix_pos > 0 && cur_pos_ == fixed_prefix_pos) {
        std::string ck_err;
        if (!save_checkpoint("", ck_err, -1, false, true, true)) {
            std::fprintf(stderr, "[uka] fixed-prefix checkpoint save failed: %s\n", ck_err.c_str());
        }
        return;
    }
    if (branch_pos > 0 && cur_pos_ == branch_pos && branch_pos < abs_end_pos) {
        // A chat branch point is a deliberate boundary like the fixed prefix:
        // the prefill chunker ended a chunk here in every turn that renders it.
        std::string ck_err;
        if (!save_checkpoint("", ck_err, -1, had_vision, true, true)) {
            std::fprintf(stderr, "[uka] branch-point checkpoint save failed: %s\n", ck_err.c_str());
        }
        return;
    }
    const int alignment = prefill_checkpoint_alignment();
    if (alignment <= 0 || abs_end_pos <= 0) return;
    const int limit = stable_end > 0 ? std::min(stable_end, abs_end_pos) : abs_end_pos;
    const int target = (limit / alignment) * alignment;
    if (target == abs_end_pos) return; // server saves the prompt end
    if (target <= 0 || cur_pos_ != target) return;
    std::string ck_err;
    if (!save_checkpoint("", ck_err, -1, had_vision)) {
        std::fprintf(stderr, "[uka] aligned prefill checkpoint save failed: %s\n", ck_err.c_str());
    }
}

bool UkaEngine::save_checkpoint(const std::string& key_in, std::string& err, int32_t next_token_hint,
                                bool had_vision, bool continuation_safe,
                                bool fixed_prefix_boundary, bool decode_produced) {
    if (!require_valid_state(err)) return false;
    if (layers_.empty()) {
        err = "save_checkpoint requires a loaded model";
        return false;
    }
    if (cached_tokens_.size() != static_cast<size_t>(cur_pos_)) {
        err = "save_checkpoint: engine state inconsistent (cur_pos != cached tokens)";
        return false;
    }
    if (!ensure_prefix_cache_identity(err)) return false;
    if (!ensure_ckpt_stage(err)) return false;
    if (!gpu_status(hipSetDevice(rt_.primary().id), err)) return false;
    hipStream_t ps = rt_.primary_stream();
    const auto& cfg = model_.config();
    const ModelGeometry geometry(cfg);
    const int n_layers = static_cast<int>(layers_.size());
    const size_t n_kv = cfg.head_count_kv;
    const size_t pos = static_cast<size_t>(cur_pos_);

    SequenceCheckpoint ck;
    if (key_in.empty()) {
        const uint64_t token_hash = ckpt_hash_tokens(cached_tokens_);
        if (twx_enabled_ && twx_model_) {
            char sha_hex[65];
            for (int i = 0; i < 32; ++i)
                std::snprintf(sha_hex + 2 * i, 3, "%02x", twx_model_->indexer_sha256()[size_t(i)]);
            sha_hex[64] = '\0';
            char auto_key[192];
            std::snprintf(auto_key, sizeof(auto_key),
                          "auto:%016llx:twx:%s:m%d:minseq%d:p%u:r%u:f%u:code-fp16",
                          static_cast<unsigned long long>(token_hash), sha_hex,
                          twx_m_blocks_, twx_min_seq_, twx_model_->proj(), twx_model_->rot(), twx_model_->flags());
            ck.key = auto_key;
            if (twx_sparse_prefill_) ck.key += ":prefill-sparse-qsa:1024-64-144";
        } else {
            // Keep the legacy no-Twindex key byte-for-byte stable; the Twindex
            // suffix's presence itself separates otherwise identical prefixes.
            char auto_key[32];
            std::snprintf(auto_key, sizeof(auto_key), "auto:%016llx",
                          static_cast<unsigned long long>(token_hash));
            ck.key = auto_key;
        }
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
    // A sampled hint cannot represent the request-local tool mask.
    ck.next_token_hint = (sampling_.tool_guard || !sampling_.legacy_greedy()) ? -1 : next_token_hint;
    ck.continuation_safe = continuation_safe;
    ck.fixed_prefix_boundary = fixed_prefix_boundary;
    ck.decode_produced = decode_produced;
    ck.cache_identity = ckpt_identity_;
    ck.alignment_boundary = cur_pos_ > 0 &&
        (cur_pos_ % prefill_checkpoint_alignment()) == 0;

    char name[64];
    // Contiguous single-tensor dump
    auto snap = [&](const char* fmt, int l, const void* dev, size_t bytes, bool helper = false) -> bool {
        CheckpointBlob b;
        std::snprintf(name, sizeof(name), fmt, l);
        b.name = name;
        b.bytes.resize(bytes);
        if (helper) {
            if (!gpu_status(hipSetDevice(rt_.helper().id), err)) return false;
            const auto st = hipMemcpy(b.bytes.data(), dev, bytes, hipMemcpyDeviceToHost);
            if (!gpu_status(hipSetDevice(rt_.primary().id), err) || !gpu_status(st, err)) return false;
        } else if (!ckpt_d2h(b.bytes.data(), dev, bytes, ps, err)) return false;
        ck.blobs.push_back(std::move(b));
        return true;
    };
    const auto* live = ckpt_store_.peek(ckpt_live_key_);
    // Compact multi-head KV dump: [n_kv heads, pos rows each] (drops the max_seq tail)
    auto snap_kv = [&](const char* fmt, int l, const void* dev, size_t head_stride_elems,
                       size_t head_bytes, size_t elem_size) -> bool {
        CheckpointBlob b;
        std::snprintf(name, sizeof(name), fmt, l);
        b.name = name;
        const auto* base = live ? live->blob(name) : nullptr;
        if (!b.capture(n_kv, head_bytes, base, [&](size_t h, size_t off, uint8_t* dst, size_t n) {
                const auto* src = static_cast<const uint8_t*>(dev) + h * head_stride_elems * elem_size;
                return ckpt_d2h(dst, src + off, n, ps, err);
            })) return false;
        ck.blobs.push_back(std::move(b));
        return true;
    };

    // Drain any in-flight async commit, then read the ACTIVE parity slot
    // (the committed state may live in pool slot 1 after verify steps).
    if (!gdn_commit_wait(ps, err)) return false;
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
            if (twx_enabled_ &&
                (!snap("twx_mean[%d]", l, twx_mean_cache_[l],
                       idx_rows * cfg.indexer_key_length * sizeof(float), twx_helper_) ||
                 !snap("twx_code[%d]", l, twx_code_cache_[l],
                       idx_rows * 64 * sizeof(__half), twx_helper_))) {
                return false;
            }
        }
    }
    if (mtp_.is_loaded() && pos) {
        // Row p uses token p+1. The final row belongs to the next branch.
        __half *k = nullptr, *v = nullptr;
        const size_t stride = size_t(max_seq_) * cfg.key_length;
        const size_t committed = (pos - 1) * cfg.key_length * sizeof(__half);
        if (!mtp_.checkpoint_kv(k, v, err) ||
            !snap_kv("mtp_k", -1, k, stride, committed, sizeof(__half)) ||
            !snap_kv("mtp_v", -1, v, stride, committed, sizeof(__half)) ||
            !snap("mtp_hidden", -1, d_R_, size_t(cfg.hc_dim()) * sizeof(float))) return false;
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
                  size_t(spec_tap_width(geometry.hidden())) * sizeof(float))) {
            return false;
        }
    }
    if (!gpu_status(hipStreamSynchronize(ps), err)) return false;

    const size_t bytes = ck.tokens.size() * sizeof(int32_t) +
        [&]() { size_t s = 0; for (const auto& b : ck.blobs) s += b.size(); return s; }();
    const std::string key = ck.key;
    bool disk_saved = false;
    if (ckpt_disk_enabled_ && !ck.had_vision && ck.continuation_safe && disk_sampling_compatible()) {
        const bool aligned = cur_pos_ > 0 && cur_pos_ % prefill_checkpoint_alignment() == 0;
        const bool reusable_boundary = aligned || ck.fixed_prefix_boundary || ck.decode_produced;
        const bool ram_fits = bytes <= ckpt_store_.max_bytes() && ckpt_store_.max_slots() > 0;
        const bool explicit_save = !key_in.empty();
        if (explicit_save || (reusable_boundary && !ram_fits)) {
            disk_saved = ckpt_disk_.save(ck, true);
            if (!disk_saved) std::fprintf(stderr, "[uka] Disk checkpoint save failed\n");
        }
        ck.disk_eligible = reusable_boundary && !disk_saved;
    }
    bool skipped_tail = false;
    if (!ckpt_store_.put(std::move(ck), &skipped_tail)) {
        if (skipped_tail) return true;
        if (disk_saved) return true;
        err = "save_checkpoint: snapshot (" + std::to_string(bytes >> 20) +
              " MiB) exceeds the UKA_CKPT_MAX_MB budget";
        return false;
    }
    ckpt_live_key_ = key;
    std::fprintf(stderr, "[uka] Checkpoint '%s' saved: pos=%d, %.1f MiB logical (%zu slots, %.1f MiB resident)\n",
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
    if (!require_valid_state(err)) return false;
    if (ck.kv_int8 != kv_int8_) {
        err = "checkpoint KV layout differs from --kv-int8 mode";
        return false;
    }
    if (ck.cur_pos < 0 || ck.cur_pos > max_seq_ ||
        ck.tokens.size() != static_cast<size_t>(ck.cur_pos)) {
        err = "checkpoint metadata inconsistent";
        return false;
    }
    if (!ensure_prefix_cache_identity(err)) return false;
    if (ck.cache_identity != ckpt_identity_) {
        err = "checkpoint model/execution identity mismatch";
        return false;
    }
    if (!ensure_ckpt_stage(err)) return false;
    if (!gpu_status(hipSetDevice(rt_.primary().id), err)) return false;
    hipStream_t ps = rt_.primary_stream();
    const auto& cfg = model_.config();
    const ModelGeometry geometry(cfg);
    const int n_layers = static_cast<int>(layers_.size());
    const size_t n_kv = cfg.head_count_kv;
    const size_t pos = static_cast<size_t>(ck.cur_pos);
    const auto* live = ckpt_store_.peek(ckpt_live_key_);
    ckpt_live_key_.clear(); // a failed upload may leave a mixture of both snapshots
    // The restore writes slot 0 below; drop any in-flight commit and make
    // slot 0 the active parity base again.
    if (gdn_commit_stream_ && !gpu_status(hipStreamSynchronize(gdn_commit_stream_), err)) return false;
    gdn_parity_ = 0;

    std::unordered_map<std::string, const CheckpointBlob*> blobs;
    for (const auto& b : ck.blobs) {
        if (!blobs.emplace(b.name, &b).second) {
            err = "duplicate checkpoint blob: " + b.name;
            return false;
        }
    }

    DiskCheckpointUpload upload(ckpt_stage_, kCkptStageBytes, ps);
    auto copy = [&](void* dst, const uint8_t* src, size_t bytes) {
        if (!ck.disk_origin) return ckpt_h2d(dst, src, bytes, ps, err);
        const auto status = upload.copy(dst, src, bytes);
        if (status == hipSuccess) return true;
        err = std::string("disk checkpoint H2D failed: ") + hipGetErrorString(status);
        return false;
    };

    char name[64];
    auto load = [&](const char* fmt, int l, void* dev, size_t bytes, bool helper = false) -> bool {
        std::snprintf(name, sizeof(name), fmt, l);
        auto it = blobs.find(name);
        if (it == blobs.end() || it->second->heads || it->second->bytes.size() != bytes) {
            err = std::string("checkpoint blob '") + name + "' missing or wrong size";
            return false;
        }
        if (helper) {
            if (!gpu_status(hipSetDevice(rt_.helper().id), err)) return false;
            const auto st = hipMemcpy(dev, it->second->bytes.data(), bytes, hipMemcpyHostToDevice);
            return gpu_status(hipSetDevice(rt_.primary().id), err) && gpu_status(st, err);
        }
        return copy(dev, it->second->bytes.data(), bytes);
    };
    auto load_kv = [&](const char* fmt, int l, void* dev, size_t head_stride_elems,
                       size_t head_bytes, size_t elem_size) -> bool {
        std::snprintf(name, sizeof(name), fmt, l);
        auto it = blobs.find(name);
        if (it == blobs.end() || it->second->heads != n_kv || it->second->head_bytes != head_bytes) {
            err = std::string("checkpoint KV layout mismatch: ") + name;
            return false;
        }
        return it->second->restore(live ? live->blob(name) : nullptr,
            [&](size_t h, size_t off, const uint8_t* src, size_t n) {
                auto* dst = static_cast<uint8_t*>(dev) + h * head_stride_elems * elem_size;
                return copy(dst + off, src, n);
            });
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
        if (idx_k_cache_[l]) {
            const size_t idx_rows = (pos + 3) >> 2;
            if (!load("idx_k[%d]", l, idx_k_cache_[l],
                      idx_rows * cfg.indexer_key_length * sizeof(__half))) return false;
            if (twx_helper_ && !load("idx_k[%d]", l, twx_helper_keys_[l],
                                     idx_rows * cfg.indexer_key_length * sizeof(__half), true)) return false;
            if (twx_enabled_ &&
                (!load("twx_mean[%d]", l, twx_mean_cache_[l],
                       idx_rows * cfg.indexer_key_length * sizeof(float), twx_helper_) ||
                 !load("twx_code[%d]", l, twx_code_cache_[l],
                       idx_rows * 64 * sizeof(__half), twx_helper_))) return false;
        }
    }
    if (mtp_.is_loaded() && pos) {
        // Row p uses token p+1. The final row belongs to the next branch.
        __half *k = nullptr, *v = nullptr;
        const size_t stride = size_t(max_seq_) * cfg.key_length;
        const size_t committed = (pos - 1) * cfg.key_length * sizeof(__half);
        if (!mtp_.checkpoint_kv(k, v, err) ||
            !load_kv("mtp_k", -1, k, stride, committed, sizeof(__half)) ||
            !load_kv("mtp_v", -1, v, stride, committed, sizeof(__half)) ||
            !load("mtp_hidden", -1, d_R_, size_t(cfg.hc_dim()) * sizeof(float))) return false;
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
                  size_t(spec_tap_width(geometry.hidden())) * sizeof(float))) {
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
        if (!gpu_status(hipMemsetAsync(d_tok_hist_, 0, size_t(tok_.vocab_size()) * sizeof(uint32_t), ps), err))
            return false;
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
    if (!gpu_status(hipStreamSynchronize(ps), err)) return false;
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
    if (ngram_branch_enabled_) {
        ngram_branch_.reset();
        if (!cached_tokens_.empty())
            ngram_branch_.append_tokens(cached_tokens_.data(), cached_tokens_.size());
    }
    return true;
}

bool UkaEngine::prefill_tokens_cached(const std::vector<int32_t>& full_prompt_ids, int32_t& next_token, int& out_cache_hit_tokens, std::string& err,
                                      const std::vector<VisionInjection>* vis_injs,
                                      PrefixCacheObservation* observation,
                                      int fixed_prefix_pos,
                                      const std::vector<int>* branch_points) {
    if (!require_valid_state(err)) return false;
    if (full_prompt_ids.empty()) {
        err = "Empty prompt";
        return false;
    }
    const bool has_vis = (vis_injs && !vis_injs->empty());
    const size_t cached_n = cached_tokens_.size();

    // Diagnostic-only overlap is captured before restore/reset mutates the live
    // state. The live scan also serves cache admission, so observation adds no
    // second pass over the live prefix. RAM/NVMe diagnostic scans are lazy:
    // successful reuse derives first_diff from the hit itself, while the deeper
    // scans run only on a miss that already requires full prefill.
    const bool live_candidate = !has_vis && (!ckpt_disk_enabled_ || !ckpt_live_had_vision_) &&
        cached_n > 0 && cached_n == static_cast<size_t>(cur_pos_) && cached_n < full_prompt_ids.size();
    size_t live_overlap = 0;
    if (live_candidate || observation) {
        const size_t live_limit = std::min(cached_n, full_prompt_ids.size());
        while (live_overlap < live_limit && cached_tokens_[live_overlap] == full_prompt_ids[live_overlap]) {
            ++live_overlap;
        }
    }
    const bool have_prior_state = cached_n > 0 || ckpt_store_.size() > 0 ||
        (ckpt_disk_enabled_ && ckpt_disk_.entry_count() > 0);
    auto finalize_observation = [&](size_t hit) {
        if (!observation) return;
        if (hit > 0) {
            observation->first_diff_pos = hit < full_prompt_ids.size() ? static_cast<int>(hit) : -1;
            observation->miss_reason = has_vis ? "vision_bypass" : "none";
            return;
        }
        size_t longest_overlap = std::max(live_overlap, ckpt_store_.longest_prefix_overlap(full_prompt_ids));
        if (ckpt_disk_enabled_) {
            longest_overlap = std::max(longest_overlap, ckpt_disk_.longest_prefix_overlap(full_prompt_ids));
        }
        observation->first_diff_pos = have_prior_state && longest_overlap < full_prompt_ids.size()
            ? static_cast<int>(longest_overlap) : -1;
        if (has_vis) {
            observation->miss_reason = "vision_bypass";
        } else {
            size_t identity_hit = 0;
            const bool identity_blocked = ckpt_store_.identity_blocked_prefix(
                full_prompt_ids, prefill_checkpoint_alignment(),
                ckpt_disk_enabled_ && disk_sampling_compatible(), ckpt_identity_, identity_hit);
            if (identity_blocked) observation->miss_reason = "identity_mismatch";
            else if (have_prior_state && longest_overlap < full_prompt_ids.size()) observation->miss_reason = "prefix_mismatch";
            else observation->miss_reason = "cold";
        }
    };

    size_t live_hit = 0;
    if (live_candidate && live_overlap == cached_n) {
        live_hit = cached_n;
    }
    // RAM checkpoint fallback: restore the stored snapshot with the longest prompt
    // prefix when it beats the live KV state, then prefill only the suffix. An
    // exact prompt match with a recorded next-token hint needs no prefill at all.
    if (!has_vis) {
        size_t ck_hit = 0;
        const bool disk_compatible = ckpt_disk_enabled_ && disk_sampling_compatible();
        const SequenceCheckpoint* ck = ckpt_store_.best_prefix_match_aligned(
            full_prompt_ids, ck_hit, prefill_checkpoint_alignment(), disk_compatible, ckpt_identity_, false,
            !sampling_.tool_guard && sampling_.legacy_greedy());
        if (disk_compatible) {
            auto disk = ckpt_disk_.best_prefix(full_prompt_ids, std::max(live_hit, ck_hit),
                                               prefill_checkpoint_alignment(), !sampling_.tool_guard && sampling_.legacy_greedy());
            if (disk) {
                const size_t hit = disk->tokens.size();
                const int32_t hint = disk->next_token_hint;
                disk->disk_origin = true;
                disk->alignment_boundary = hit > 0 &&
                    (hit % static_cast<size_t>(prefill_checkpoint_alignment())) == 0;
                const std::string promoted_key = disk->key;
                if (restore_checkpoint_state_(*disk, err)) {
                    if (ckpt_store_.put(std::move(*disk))) {
                        ckpt_store_.note_hit(promoted_key);
                        ckpt_live_key_ = promoted_key;
                    }
                    out_cache_hit_tokens = static_cast<int>(hit);
                    std::fprintf(stderr, "[uka] Restored disk checkpoint: pos=%zu\n", hit);
                    finalize_observation(hit);
                    if (hit == full_prompt_ids.size()) {
                        next_token = hint;
                        return true;
                    }
                    std::vector<int32_t> suffix(full_prompt_ids.begin() + hit, full_prompt_ids.end());
                    return prefill_tokens(suffix, next_token, err, nullptr, fixed_prefix_pos, branch_points);
                }
                std::fprintf(stderr, "[uka] Disk checkpoint restore failed: %s\n", err.c_str());
                err.clear();
                live_hit = 0; // A failed restore may have overwritten live tensors.
            }
        }
        if (ck && ck_hit > live_hit) {
            const int32_t hint = ck->next_token_hint;
            const std::string hit_key = ck->key;
            if (!restore_checkpoint_state_(*ck, err)) return false;
            ckpt_live_key_ = hit_key;
            ckpt_store_.note_hit(hit_key);
            out_cache_hit_tokens = static_cast<int>(ck_hit);
            finalize_observation(ck_hit);
            if (ck_hit == full_prompt_ids.size()) {
                next_token = hint;
                return true;
            }
            std::vector<int32_t> suffix(full_prompt_ids.begin() + ck_hit, full_prompt_ids.end());
            return prefill_tokens(suffix, next_token, err, nullptr, fixed_prefix_pos, branch_points);
        }
    }
    if (live_hit > 0) {
        out_cache_hit_tokens = static_cast<int>(live_hit);
        finalize_observation(live_hit);
        std::vector<int32_t> suffix(full_prompt_ids.begin() + live_hit, full_prompt_ids.end());
        return prefill_tokens(suffix, next_token, err, nullptr, fixed_prefix_pos, branch_points);
    }
    out_cache_hit_tokens = 0;
    finalize_observation(0);
    reset_state();
    return prefill_tokens(full_prompt_ids, next_token, err, vis_injs, fixed_prefix_pos, branch_points);
}

} // namespace uka
