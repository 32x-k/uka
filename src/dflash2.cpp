#include "engine_mix.hpp"
#include "uka/dflash2.hpp"
#include "uka/env_flags.hpp"
#include "uka/mtp.hpp"
#include "uka/qwen4_kernels.hpp"
#include "uka/prefill_kernels.hpp"
#include "uka/kernels.hpp"
#include "uka/spec_sampling.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <immintrin.h>
#include <thread>
#include <unordered_map>
#include <vector>

namespace uka {

namespace {

inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_fp16_bits(float v) {
    __half h = __float2half(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

template <typename T>
bool alloc_dev(T*& ptr, size_t count, std::vector<void*>& pool, std::string& err) {
    void* p = nullptr;
    hipError_t st = hipMalloc(&p, count * sizeof(T));
    if (st != hipSuccess) {
        err = std::string("DFlash2 hipMalloc failed: ") + hipGetErrorString(st);
        return false;
    }
    ptr = static_cast<T*>(p);
    pool.push_back(p);
    return true;
}

struct SafeTensorEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    size_t off_beg = 0;
    size_t off_end = 0;
};

// Minimal zero-dependency safetensors JSON header parser
bool parse_safetensors_header(const char* json, size_t len, std::unordered_map<std::string, SafeTensorEntry>& out, std::string& err) {
    size_t pos = 0;
    auto skip_ws = [&]() {
        while (pos < len && (json[pos] == ' ' || json[pos] == '\n' || json[pos] == '\r' || json[pos] == '\t')) ++pos;
    };
    auto parse_str = [&](std::string& s) -> bool {
        skip_ws();
        if (pos >= len || json[pos] != '"') return false;
        ++pos;
        s.clear();
        while (pos < len && json[pos] != '"') {
            if (json[pos] == '\\' && pos + 1 < len) ++pos;
            s.push_back(json[pos++]);
        }
        if (pos >= len || json[pos] != '"') return false;
        ++pos;
        return true;
    };
    auto parse_int = [&](int64_t& v) -> bool {
        skip_ws();
        if (pos >= len) return false;
        bool neg = false;
        if (json[pos] == '-') { neg = true; ++pos; }
        if (pos >= len || json[pos] < '0' || json[pos] > '9') return false;
        int64_t x = 0;
        while (pos < len && json[pos] >= '0' && json[pos] <= '9') {
            x = x * 10 + (json[pos++] - '0');
        }
        v = neg ? -x : x;
        return true;
    };
    std::function<void()> skip_val = [&]() {
        skip_ws();
        if (pos >= len) return;
        if (json[pos] == '"') {
            std::string dummy;
            parse_str(dummy);
        } else if (json[pos] == '{') {
            ++pos;
            while (pos < len) {
                skip_ws();
                if (pos < len && json[pos] == '}') { ++pos; return; }
                std::string k;
                if (!parse_str(k)) return;
                skip_ws();
                if (pos < len && json[pos] == ':') ++pos;
                skip_val();
                skip_ws();
                if (pos < len && json[pos] == ',') ++pos;
            }
        } else if (json[pos] == '[') {
            ++pos;
            while (pos < len) {
                skip_ws();
                if (pos < len && json[pos] == ']') { ++pos; return; }
                skip_val();
                skip_ws();
                if (pos < len && json[pos] == ',') ++pos;
            }
        } else {
            while (pos < len && json[pos] != ',' && json[pos] != '}' && json[pos] != ']' &&
                   json[pos] != ' ' && json[pos] != '\n' && json[pos] != '\r' && json[pos] != '\t') ++pos;
        }
    };

    skip_ws();
    if (pos >= len || json[pos] != '{') { err = "Invalid safetensors JSON header"; return false; }
    ++pos;
    while (pos < len) {
        skip_ws();
        if (pos < len && json[pos] == '}') break;
        std::string key;
        if (!parse_str(key)) { err = "Failed to parse safetensors key"; return false; }
        skip_ws();
        if (pos >= len || json[pos] != ':') { err = "Expected ':' in safetensors header"; return false; }
        ++pos;
        skip_ws();
        if (key == "__metadata__") {
            skip_val();
        } else {
            if (pos >= len || json[pos] != '{') { err = "Expected object for tensor " + key; return false; }
            ++pos;
            SafeTensorEntry e;
            while (pos < len) {
                skip_ws();
                if (pos < len && json[pos] == '}') { ++pos; break; }
                std::string fk;
                if (!parse_str(fk)) { err = "Failed to parse tensor field"; return false; }
                skip_ws();
                if (pos < len && json[pos] == ':') ++pos;
                skip_ws();
                if (fk == "dtype") {
                    parse_str(e.dtype);
                } else if (fk == "shape") {
                    if (pos < len && json[pos] == '[') ++pos;
                    while (pos < len) {
                        skip_ws();
                        if (pos < len && json[pos] == ']') { ++pos; break; }
                        int64_t dim = 0;
                        parse_int(dim);
                        e.shape.push_back(dim);
                        skip_ws();
                        if (pos < len && json[pos] == ',') ++pos;
                    }
                } else if (fk == "data_offsets") {
                    if (pos < len && json[pos] == '[') ++pos;
                    int64_t b = 0, ed = 0;
                    parse_int(b);
                    skip_ws();
                    if (pos < len && json[pos] == ',') ++pos;
                    parse_int(ed);
                    skip_ws();
                    if (pos < len && json[pos] == ']') ++pos;
                    e.off_beg = static_cast<size_t>(b);
                    e.off_end = static_cast<size_t>(ed);
                } else {
                    skip_val();
                }
                skip_ws();
                if (pos < len && json[pos] == ',') ++pos;
            }
            out.emplace(std::move(key), std::move(e));
        }
        skip_ws();
        if (pos < len && json[pos] == ',') ++pos;
    }
    return true;
}

// Parallel CPU quantize BF16 [N, K] -> 16B-aligned UKA_Q8 (qs[N][K] + fp16 d[N][K/32])
void quantize_bf16_to_uka_q8(const uint16_t* src, int N, int K, std::vector<uint8_t>& dst) {
    const int nb = K / 32;
    const size_t qs_bytes = static_cast<size_t>(N) * K;
    const size_t sc_bytes = static_cast<size_t>(N) * nb * sizeof(uint16_t);
    dst.resize(qs_bytes + sc_bytes);
    int8_t* qs = reinterpret_cast<int8_t*>(dst.data());
    uint16_t* sc = reinterpret_cast<uint16_t*>(dst.data() + qs_bytes);

    const int n_threads = std::min(16, std::max(1, static_cast<int>(std::thread::hardware_concurrency())));
    std::vector<std::thread> threads;
    threads.reserve(n_threads);
    for (int t = 0; t < n_threads; ++t) {
        const int r0 = (N * t) / n_threads;
        const int r1 = (N * (t + 1)) / n_threads;
        threads.emplace_back([=]() {
            for (int r = r0; r < r1; ++r) {
                const uint16_t* srow = src + static_cast<size_t>(r) * K;
                int8_t* qrow = qs + static_cast<size_t>(r) * K;
                uint16_t* drow = sc + static_cast<size_t>(r) * nb;
                for (int b = 0; b < nb; ++b) {
                    float vals[32];
                    float amax = 0.0f;
                    for (int j = 0; j < 32; ++j) {
                        float v = bf16_bits_to_f32(srow[b * 32 + j]);
                        vals[j] = v;
                        amax = std::max(amax, std::fabs(v));
                    }
                    const float d = amax / 127.0f;
                    const uint16_t d16 = f32_to_fp16_bits(d);
                    drow[b] = d16;
                    __half dh;
                    std::memcpy(&dh, &d16, 2);
                    const float df = __half2float(dh);
                    const float inv_d = (df > 0.0f) ? (1.0f / df) : 0.0f;
                    for (int j = 0; j < 32; ++j) {
                        int q = static_cast<int>(std::lrintf(vals[j] * inv_d));
                        qrow[b * 32 + j] = static_cast<int8_t>(std::clamp(q, -127, 127));
                    }
                }
            }
        });
    }
    for (auto& th : threads) th.join();
}

} // namespace

DFlash2Drafter::~DFlash2Drafter() {
    unload();
}

void DFlash2Drafter::destroy_draft_graphs() {
    bool any = false;
    for (int i = 0; i < 16; ++i) {
        if (draft_graphs_[i]) { any = true; break; }
    }
    if (!any) return;
    hipSetDevice(primary_dev_id_);
    for (int i = 0; i < 16; ++i) {
        if (draft_graphs_[i]) {
            hipGraphExecDestroy(draft_graphs_[i]);
            draft_graphs_[i] = nullptr;
        }
    }
}

void DFlash2Drafter::unload() {
    if (!loaded_ && vram_allocs_.empty() && !h_sel_) return;
    hipSetDevice(primary_dev_id_);
    destroy_draft_graphs();
    if (ev_done_)      { hipEventDestroy(ev_done_); ev_done_ = nullptr; }
    if (h_sel_)        { hipHostFree(h_sel_); h_sel_ = nullptr; d_sel_ = nullptr; }
    if (gathered_out_) { hipFree(gathered_out_); gathered_out_ = nullptr; }
    if (d_row_to_tok_) { hipFree(d_row_to_tok_); d_row_to_tok_ = nullptr; }
    for (void* p : vram_allocs_) hipFree(p);
    vram_allocs_.clear();
    d_attn_splits_ = nullptr;
    d_head_q_ = nullptr;
    d_head_scale_ = nullptr;
    layers_.clear();
    active_out_ptr_ = nullptr;
    active_vocab_ = vocab_size_;
    loaded_ = false;
}

void DFlash2Drafter::reset() {
    ctx_next_ = 0;
}

int DFlash2Drafter::window_tail_skip(int rows, int start_pos, int win_floor) {
    if (start_pos >= win_floor) return 0;
    return std::min(rows, win_floor - start_pos);
}

int DFlash2Drafter::commit_skip_rows(int rows, int start_pos, int win_floor, int committed_hi,
                                     int sliding_window) {
    int floor = win_floor;
    const int horizon = start_pos + rows - sliding_window;
    if (horizon > floor) floor = horizon;
    if (committed_hi > floor) floor = committed_hi;
    return window_tail_skip(rows, start_pos, floor);
}

bool DFlash2Drafter::load(
    const std::string& dir_path,
    const void* main_token_embd_q8_0,
    TensorType main_embd_type,
    TensorType main_output_type,
    const void* main_output_ptr,
    int vocab_size,
    int primary_dev_id,
    std::string& err,
    int target_hidden_size) {
    unload();
    if (!load_dflash2_config(dir_path, cfg_, err)) return false;
    if (cfg_.head_dim != 128 || (cfg_.hidden_size & 15) != 0 ||
        cfg_.num_attention_heads % cfg_.num_key_value_heads != 0 ||
        (cfg_.num_attention_heads / cfg_.num_key_value_heads) % 4 != 0 ||
        (cfg_.block_size != 8 && cfg_.block_size != 16) || cfg_.selector_top_k != 16 ||
        cfg_.conv_kernel_size != 2 || cfg_.conv_group_size != 16) {
        err = "Unsupported DFlash2 config: " + dflash2_config_summary(cfg_);
        return false;
    }
    if (const char* sw = std::getenv("UKA_DFLASH_RING_WINDOW"); sw && *sw) {
        const int override_window = std::atoi(sw);
        if (override_window < cfg_.sliding_window || override_window > 8192) {
            err = "UKA_DFLASH_RING_WINDOW must be in [checkpoint_window, 8192]";
            return false;
        }
        cfg_.sliding_window = override_window;
    }
    target_hidden_size_ = target_hidden_size > 0 ? target_hidden_size : cfg_.hidden_size;
    unsigned mix_rows = 0;
    if (main_embd_type == TensorType::MIX1) {
        const auto* embedding = static_cast<const mix::Runtime::Projection*>(main_token_embd_q8_0);
        if (!embedding || embedding->cols != unsigned(cfg_.hidden_size) ||
            (cfg_.mask_token_id < 0 || unsigned(cfg_.mask_token_id) >= embedding->rows) || unsigned(vocab_size) > embedding->rows) {
            err = "DFlash2 MIX1 mask token or embedding shape is unsupported";
            return false;
        }
        mix_rows = embedding->rows;
    }
    rms_eps_   = cfg_.rms_norm_eps;
    rope_theta_ = cfg_.rope_theta;
    layers_.assign(cfg_.num_layers, LayerWeights{});
    primary_dev_id_  = primary_dev_id;
    vocab_size_      = vocab_size;
    ctx_next_        = 0;
    {
        const char* e = std::getenv("UKA_NO_DFLASH_OPT");
        opt_enabled_ = !(e && e[0] == '1');
    }
    main_embd_q8_0_  = main_token_embd_q8_0;
    main_embd_type_  = main_embd_type;
    main_out_type_   = main_output_type;
    main_out_ptr_    = main_output_ptr;
    active_out_ptr_  = main_output_ptr;
    active_vocab_    = vocab_size;

    std::string st_path = dir_path;
    if (!st_path.empty() && st_path.back() != '/') st_path += '/';
    if (st_path.size() < 12 || st_path.substr(st_path.size() - 12) != ".safetensors") {
        st_path += "model.safetensors";
    } else {
        st_path = dir_path;
    }

    int fd = ::open(st_path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "Failed to open DFlash2 safetensors: " + st_path;
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 16) {
        ::close(fd);
        err = "Invalid DFlash2 safetensors file size";
        return false;
    }
    const size_t file_size = static_cast<size_t>(st.st_size);
    void* mapped = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) {
        err = "mmap failed for DFlash2 safetensors";
        return false;
    }
    auto unmap_file = [&]() { ::munmap(mapped, file_size); };

    const uint8_t* base = static_cast<const uint8_t*>(mapped);
    uint64_t hdr_len = 0;
    std::memcpy(&hdr_len, base, 8);
    if (8 + hdr_len > file_size) {
        unmap_file();
        err = "Corrupt DFlash2 safetensors header length";
        return false;
    }

    std::unordered_map<std::string, SafeTensorEntry> tensors;
    if (!parse_safetensors_header(reinterpret_cast<const char*>(base + 8), hdr_len, tensors, err)) {
        unmap_file();
        return false;
    }
    const uint8_t* data_base = base + 8 + hdr_len;

    hipSetDevice(primary_dev_id_);

    size_t total_vram = 0;
    auto upload_f32 = [&](const std::string& name, float*& dst, size_t expected_elems) -> bool {
        auto it = tensors.find(name);
        if (it == tensors.end()) { err = "Missing DFlash2 tensor: " + name; return false; }
        const size_t nbytes = it->second.off_end - it->second.off_beg;
        if (nbytes != expected_elems * 2) { err = "Shape mismatch for DFlash2 tensor: " + name; return false; }
        const uint16_t* src = reinterpret_cast<const uint16_t*>(data_base + it->second.off_beg);
        std::vector<float> tmp(expected_elems);
        for (size_t i = 0; i < expected_elems; ++i) tmp[i] = bf16_bits_to_f32(src[i]);
        if (!alloc_dev(dst, expected_elems, vram_allocs_, err)) return false;
        hipMemcpy(dst, tmp.data(), expected_elems * sizeof(float), hipMemcpyHostToDevice);
        total_vram += expected_elems * sizeof(float);
        return true;
    };

    auto upload_bf16 = [&](const std::string& name, uint16_t*& dst, size_t expected_elems,
                           bool selector_vocab = false) -> bool {
        auto it = tensors.find(name);
        if (it == tensors.end()) { err = "Missing DFlash2 tensor: " + name; return false; }
        const size_t nbytes = it->second.off_end - it->second.off_beg;
        // MIX1 has a logical BPE vocabulary and a padded checkpoint table.
        const size_t expected_bytes = expected_elems * sizeof(uint16_t);
        const bool padded = selector_vocab && mix_rows && it->second.shape.size() == 2 &&
            it->second.shape[0] == mix_rows && it->second.shape[1] == cfg_.selector_rank &&
            nbytes == size_t(mix_rows) * cfg_.selector_rank * sizeof(uint16_t);
        if (nbytes != expected_bytes && !padded) { err = "Shape mismatch for DFlash2 tensor: " + name; return false; }
        if (!alloc_dev(dst, expected_elems, vram_allocs_, err)) return false;
        hipMemcpy(dst, data_base + it->second.off_beg, expected_bytes, hipMemcpyHostToDevice);
        total_vram += expected_bytes;
        return true;
    };

    auto upload_uka_q8 = [&](const std::string& name, void*& dst, int N, int K) -> bool {
        auto it = tensors.find(name);
        if (it == tensors.end()) { err = "Missing DFlash2 tensor: " + name; return false; }
        const size_t nbytes = it->second.off_end - it->second.off_beg;
        if (nbytes != static_cast<size_t>(N) * K * 2) { err = "Shape mismatch for DFlash2 tensor: " + name; return false; }
        const uint16_t* src = reinterpret_cast<const uint16_t*>(data_base + it->second.off_beg);
        std::vector<uint8_t> qbuf;
        quantize_bf16_to_uka_q8(src, N, K, qbuf);
        uint8_t* dp = nullptr;
        if (!alloc_dev(dp, qbuf.size(), vram_allocs_, err)) return false;
        hipMemcpy(dp, qbuf.data(), qbuf.size(), hipMemcpyHostToDevice);
        dst = dp;
        total_vram += qbuf.size();
        return true;
    };

    // Global tensors. fc.weight is [draft_hidden, tap_count * target_hidden].
    const int fc_in = tap_width();
    if (!upload_uka_q8("fc.weight", w_fc_, cfg_.hidden_size, fc_in) ||
        !upload_f32("hidden_norm.weight", w_hidden_norm_, cfg_.hidden_size) ||
        !upload_f32("norm.weight", w_final_norm_, cfg_.hidden_size)) {
        unmap_file();
        unload();
        return false;
    }

    // Selector weights are optional. When absent, zeroed projection/codebooks make
    // every pairwise edge exactly zero, cleanly reducing tree expansion to the
    // per-position top-16 logits while preserving the same downstream interface.
    const bool has_sel_proj = tensors.count("candidate_selector.hidden_projection.weight") != 0;
    const bool has_pred_cb  = tensors.count("candidate_selector.predecessor_codebook") != 0;
    const bool has_succ_cb  = tensors.count("candidate_selector.successor_codebook") != 0;
    if (has_sel_proj != has_pred_cb || has_sel_proj != has_succ_cb) {
        err = "Partial DFlash2 candidate_selector weights";
        unmap_file();
        unload();
        return false;
    }
    if (has_sel_proj) {
        if (!upload_uka_q8("candidate_selector.hidden_projection.weight", w_sel_proj_, cfg_.selector_rank, cfg_.hidden_size) ||
            !upload_bf16("candidate_selector.predecessor_codebook", w_pred_cb_, static_cast<size_t>(vocab_size_) * cfg_.selector_rank, true) ||
            !upload_bf16("candidate_selector.successor_codebook", w_succ_cb_, static_cast<size_t>(vocab_size_) * cfg_.selector_rank, true)) {
            unmap_file();
            unload();
            return false;
        }
    } else {
        const size_t proj_bytes = static_cast<size_t>(cfg_.selector_rank) * cfg_.hidden_size +
                                  static_cast<size_t>(cfg_.selector_rank) * (cfg_.hidden_size / 32) * sizeof(uint16_t);
        uint8_t* zproj = nullptr;
        if (!alloc_dev(zproj, proj_bytes, vram_allocs_, err) ||
            !alloc_dev(w_pred_cb_, static_cast<size_t>(vocab_size_) * cfg_.selector_rank, vram_allocs_, err) ||
            !alloc_dev(w_succ_cb_, static_cast<size_t>(vocab_size_) * cfg_.selector_rank, vram_allocs_, err)) {
            unmap_file();
            unload();
            return false;
        }
        hipMemset(zproj, 0, proj_bytes);
        hipMemset(w_pred_cb_, 0, static_cast<size_t>(vocab_size_) * cfg_.selector_rank * sizeof(uint16_t));
        hipMemset(w_succ_cb_, 0, static_cast<size_t>(vocab_size_) * cfg_.selector_rank * sizeof(uint16_t));
        w_sel_proj_ = zproj;
        total_vram += proj_bytes + 2 * static_cast<size_t>(vocab_size_) * cfg_.selector_rank * sizeof(uint16_t);
    }

    // 5 Draft Transformer layers + 2048-slot ring KV caches
    for (int l = 0; l < cfg_.num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        auto& lw = layers_[l];
        if (!upload_f32(p + "input_layernorm.weight", lw.input_norm, cfg_.hidden_size) ||
            !upload_f32(p + "attention_conv.base_kernel", lw.attn_conv_base, 4 * cfg_.hidden_size) ||
            !upload_uka_q8(p + "attention_conv.kernel_projection.weight", lw.attn_conv_proj, cfg_.conv_width(), cfg_.hidden_size) ||
            !upload_uka_q8(p + "self_attn.q_proj.weight", lw.q_proj, cfg_.num_attention_heads * cfg_.head_dim, cfg_.hidden_size) ||
            !upload_uka_q8(p + "self_attn.k_proj.weight", lw.k_proj, cfg_.num_key_value_heads * cfg_.head_dim, cfg_.hidden_size) ||
            !upload_uka_q8(p + "self_attn.v_proj.weight", lw.v_proj, cfg_.num_key_value_heads * cfg_.head_dim, cfg_.hidden_size) ||
            !upload_f32(p + "self_attn.q_norm.weight", lw.q_norm, cfg_.head_dim) ||
            !upload_f32(p + "self_attn.k_norm.weight", lw.k_norm, cfg_.head_dim) ||
            !upload_uka_q8(p + "self_attn.o_proj.weight", lw.o_proj, cfg_.hidden_size, cfg_.num_attention_heads * cfg_.head_dim) ||
            !upload_f32(p + "post_attention_layernorm.weight", lw.post_attn_norm, cfg_.hidden_size) ||
            !upload_f32(p + "mlp_conv.base_kernel", lw.mlp_conv_base, 4 * cfg_.hidden_size) ||
            !upload_uka_q8(p + "mlp_conv.kernel_projection.weight", lw.mlp_conv_proj, cfg_.conv_width(), cfg_.hidden_size) ||
            !upload_uka_q8(p + "mlp.gate_proj.weight", lw.gate_proj, cfg_.intermediate_size, cfg_.hidden_size) ||
            !upload_uka_q8(p + "mlp.up_proj.weight", lw.up_proj, cfg_.intermediate_size, cfg_.hidden_size) ||
            !upload_uka_q8(p + "mlp.down_proj.weight", lw.down_proj, cfg_.hidden_size, cfg_.intermediate_size) ||
            !alloc_dev(lw.ring_k, static_cast<size_t>(cfg_.num_key_value_heads) * cfg_.sliding_window * cfg_.head_dim, vram_allocs_, err) ||
            !alloc_dev(lw.ring_v, static_cast<size_t>(cfg_.num_key_value_heads) * cfg_.sliding_window * cfg_.head_dim, vram_allocs_, err)) {
            unmap_file();
            unload();
            return false;
        }
        total_vram += 2 * static_cast<size_t>(cfg_.num_key_value_heads) * cfg_.sliding_window * cfg_.head_dim * sizeof(__half);
    }
    unmap_file();

    // Scratch buffers
    if (!alloc_dev(d_c_proj_,    size_t(kCommitChunk) * cfg_.hidden_size, vram_allocs_, err) ||
        !alloc_dev(d_c_hid_,     size_t(kCommitChunk) * cfg_.hidden_size, vram_allocs_, err) ||
        !alloc_dev(d_c_k_,       size_t(kCommitChunk) * cfg_.num_key_value_heads * cfg_.head_dim, vram_allocs_, err) ||
        !alloc_dev(d_c_v_,       size_t(kCommitChunk) * cfg_.num_key_value_heads * cfg_.head_dim, vram_allocs_, err) ||
        !alloc_dev(d_blk_toks_,  kMaxBlockRows, vram_allocs_, err) ||
        !alloc_dev(d_hid_[0],    size_t(kMaxBlockRows) * cfg_.hidden_size, vram_allocs_, err) ||
        !alloc_dev(d_hid_[1],    size_t(kMaxBlockRows) * cfg_.hidden_size, vram_allocs_, err) ||
        !alloc_dev(d_norm_,      size_t(kMaxBlockRows) * cfg_.hidden_size, vram_allocs_, err) ||
        !alloc_dev(d_dyn_,       size_t(kMaxBlockRows) * cfg_.conv_width(), vram_allocs_, err) ||
        !alloc_dev(d_conv_,      size_t(kMaxBlockRows) * cfg_.hidden_size, vram_allocs_, err) ||
        !alloc_dev(d_q_,         size_t(kMaxBlockRows) * cfg_.num_attention_heads * cfg_.head_dim, vram_allocs_, err) ||
        !alloc_dev(d_k_,         size_t(kMaxBlockRows) * cfg_.num_key_value_heads * cfg_.head_dim, vram_allocs_, err) ||
        !alloc_dev(d_v_,         size_t(kMaxBlockRows) * cfg_.num_key_value_heads * cfg_.head_dim, vram_allocs_, err) ||
        !alloc_dev(d_q_fp16_,    size_t(kMaxBlockRows) * cfg_.num_attention_heads * cfg_.head_dim, vram_allocs_, err) ||
        !alloc_dev(d_k_blk_,     size_t(kMaxBlockRows) * cfg_.num_key_value_heads * cfg_.head_dim, vram_allocs_, err) ||
        !alloc_dev(d_v_blk_,     size_t(kMaxBlockRows) * cfg_.num_key_value_heads * cfg_.head_dim, vram_allocs_, err) ||
        !alloc_dev(d_attn_out_,  size_t(kMaxBlockRows) * cfg_.num_attention_heads * cfg_.head_dim, vram_allocs_, err) ||
        !alloc_dev(d_proj_,      size_t(kMaxBlockRows) * cfg_.hidden_size, vram_allocs_, err) ||
        !alloc_dev(d_res_,       size_t(kMaxBlockRows) * cfg_.hidden_size, vram_allocs_, err) ||
        !alloc_dev(d_gate_,      size_t(kMaxBlockRows) * cfg_.intermediate_size, vram_allocs_, err) ||
        !alloc_dev(d_up_,        size_t(kMaxBlockRows) * cfg_.intermediate_size, vram_allocs_, err) ||
        !alloc_dev(d_final_,     size_t(kMaxBlockRows) * cfg_.hidden_size, vram_allocs_, err) ||
        !alloc_dev(d_logits_,    size_t(15) * vocab_size_, vram_allocs_, err) ||
        !alloc_dev(d_sel_hid_,   size_t(15) * cfg_.selector_rank, vram_allocs_, err) ||
        !alloc_dev(d_part_ids_,  size_t(15) * 32 * 16, vram_allocs_, err) ||
        !alloc_dev(d_part_vals_, size_t(15) * 32 * 16, vram_allocs_, err)) {
        unload();
        return false;
    }
    hipDeviceProp_t device{};
    const bool fast_2560 = cfg_.hidden_size == 2560 && env_flag_default_on(std::getenv("UKA_DRAFTER_FAST"));
    const bool legacy_2048 = cfg_.hidden_size == 2048 && main_out_type_ == TensorType::UKA_Q8;
    if ((legacy_2048 || fast_2560) && cfg_.num_layers == 5 && cfg_.block_size == 8 &&
        !std::getenv("UKA_DFLASH2_BASELINE") &&
        hipGetDeviceProperties(&device, primary_dev_id_) == hipSuccess &&
        std::string_view(device.gcnArchName).starts_with("gfx1201")) {
        if (legacy_2048) {
            if (!alloc_dev(d_attn_splits_, size_t(kMaxBlockRows) * cfg_.num_attention_heads *
                           kernels::kDFlash2AttentionSplits * kernels::kDFlash2AttentionPartial,
                           vram_allocs_, err)) return false;
            if (!std::getenv("UKA_DFLASH2_F32_HEAD")) {
                const int q8_width = std::max({cfg_.hidden_size, cfg_.intermediate_size,
                                               cfg_.num_attention_heads * cfg_.head_dim});
                if (!alloc_dev(d_head_q_, size_t(kMaxBlockRows) * q8_width, vram_allocs_, err) ||
                    !alloc_dev(d_head_scale_, size_t(kMaxBlockRows) * (q8_width / 32),
                               vram_allocs_, err)) return false;
            }
        } else {
            // Reuse the large logits scratch for transient attention partials and
            // quantized activations. Both are consumed before the LM head writes
            // logits, so the opt-in 2560 draft path adds no VRAM allocation.
            auto* scratch = reinterpret_cast<uint8_t*>(d_logits_);
            const size_t attn_bytes = size_t(kMaxBlockRows) * cfg_.num_attention_heads *
                kernels::kDFlash2AttentionSplits * kernels::kDFlash2AttentionPartial * sizeof(float);
            const int q8_width = std::max({cfg_.hidden_size, cfg_.intermediate_size,
                                           cfg_.num_attention_heads * cfg_.head_dim});
            const size_t q8_bytes = size_t(kMaxBlockRows) * q8_width;
            const size_t scale_bytes = size_t(kMaxBlockRows) * (q8_width / 32) * sizeof(float);
            const size_t scratch_bytes = size_t(15) * vocab_size_ * sizeof(float);
            if (attn_bytes + q8_bytes + scale_bytes > scratch_bytes) return false;
            d_attn_splits_ = reinterpret_cast<float*>(scratch);
            if (!std::getenv("UKA_DFLASH2_F32_HEAD")) {
                d_head_q_ = reinterpret_cast<int8_t*>(scratch + attn_bytes);
                d_head_scale_ = reinterpret_cast<float*>(scratch + attn_bytes + q8_bytes);
            }
        }
    }


    if (hipHostMalloc(&h_sel_, sizeof(SelectorHostBuf), hipHostMallocMapped) != hipSuccess ||
        hipHostGetDevicePointer(reinterpret_cast<void**>(&d_sel_), h_sel_, 0) != hipSuccess) {
        err = "Failed to allocate DFlash2 pinned selector buffer";
        unload();
        return false;
    }
    hipEventCreateWithFlags(&ev_done_, hipEventDisableTiming);

    loaded_ = true;
    std::fprintf(stderr, "[uka-dflash2] Loaded %s (%.1f MiB UKA_Q8+BF16+RingKV on R9700 VRAM, %d layers, window=%d, %s, taps=%d, rope_theta=%.0f)\n",
                 st_path.c_str(), double(total_vram) / (1024.0 * 1024.0), cfg_.num_layers,
                 cfg_.sliding_window, cfg_.causal ? "causal" : "non-causal", cfg_.tap_count(), double(cfg_.rope_theta));
    return true;
}

bool DFlash2Drafter::commit_context(const float* captured_dev, int rows, int start_pos, hipStream_t ps, std::string& err) {
    return commit_window(captured_dev, rows, start_pos, INT32_MIN, ps, err);
}

bool DFlash2Drafter::commit_window(const float* captured_dev, int rows, int start_pos, int win_floor,
                                   hipStream_t ps, std::string& err) {
    if (!loaded_) { err = "DFlash2 not loaded"; return false; }
    if (rows <= 0) return true;

    // Skip dead work: rows outside the final sliding window and rows already
    // committed (identical bytes would be re-written anyway).
    const int hi   = opt_enabled_ ? ctx_next_ : INT32_MIN;
    const int skip = commit_skip_rows(rows, start_pos, win_floor, hi, cfg_.sliding_window);
    const int kInDim = tap_width();

    for (int off = skip; off < rows; off += kCommitChunk) {
        const int chunk = std::min(kCommitChunk, rows - off);
        const float* in_ptr = captured_dev + static_cast<size_t>(off) * kInDim;
        kernels::launch_gemm(TensorType::UKA_Q8, w_fc_, in_ptr, d_c_proj_, chunk, cfg_.hidden_size, kInDim, ps);
        kernels::launch_rms_norm_grouped(d_c_proj_, w_hidden_norm_, d_c_hid_, cfg_.hidden_size, chunk, 1, rms_eps_, ps);
        for (int l = 0; l < cfg_.num_layers; ++l) {
            kernels::launch_gemm(TensorType::UKA_Q8, layers_[l].k_proj, d_c_hid_, d_c_k_, chunk, cfg_.num_key_value_heads * cfg_.head_dim, cfg_.hidden_size, ps);
            kernels::launch_gemm(TensorType::UKA_Q8, layers_[l].v_proj, d_c_hid_, d_c_v_, chunk, cfg_.num_key_value_heads * cfg_.head_dim, cfg_.hidden_size, ps);
            kernels::launch_dflash2_context_kv_write(
                d_c_k_, d_c_v_, layers_[l].k_norm, layers_[l].ring_k, layers_[l].ring_v,
                chunk, start_pos + off, cfg_.num_key_value_heads, cfg_.head_dim, cfg_.sliding_window, rope_theta_, rms_eps_, ps);
        }
    }
    // High-water mark only advances on a contiguous frontier extension, so
    // positions >= ctx_next_ are never wrongly skipped by later commits.
    if (opt_enabled_ && start_pos <= ctx_next_ && start_pos + rows > ctx_next_) {
        ctx_next_ = start_pos + rows;
    }
    return true;
}

bool DFlash2Drafter::commit_context_remapped(const float* captured_dev, int rows,
                                             int write_start_pos, int rope_start_pos,
                                             hipStream_t ps, std::string& err) {
    if (!loaded_) { err = "DFlash2 not loaded"; return false; }
    if (rows <= 0) return true;
    const int kInDim = tap_width();
    for (int off = 0; off < rows; off += kCommitChunk) {
        const int chunk = std::min(kCommitChunk, rows - off);
        const float* in_ptr = captured_dev + static_cast<size_t>(off) * kInDim;
        kernels::launch_gemm(TensorType::UKA_Q8, w_fc_, in_ptr, d_c_proj_, chunk, cfg_.hidden_size, kInDim, ps);
        kernels::launch_rms_norm_grouped(d_c_proj_, w_hidden_norm_, d_c_hid_, cfg_.hidden_size, chunk, 1, rms_eps_, ps);
        for (int l = 0; l < cfg_.num_layers; ++l) {
            kernels::launch_gemm(TensorType::UKA_Q8, layers_[l].k_proj, d_c_hid_, d_c_k_, chunk, cfg_.num_key_value_heads * cfg_.head_dim, cfg_.hidden_size, ps);
            kernels::launch_gemm(TensorType::UKA_Q8, layers_[l].v_proj, d_c_hid_, d_c_v_, chunk, cfg_.num_key_value_heads * cfg_.head_dim, cfg_.hidden_size, ps);
            kernels::launch_dflash2_context_kv_write(
                d_c_k_, d_c_v_, layers_[l].k_norm, layers_[l].ring_k, layers_[l].ring_v,
                chunk, write_start_pos + off, cfg_.num_key_value_heads, cfg_.head_dim,
                cfg_.sliding_window, rope_theta_, rms_eps_, ps, rope_start_pos + off);
        }
    }
    return true;
}

bool DFlash2Drafter::project_context_hidden(const float* captured_dev, int rows,
                                            float* hidden_out_dev, hipStream_t ps, std::string& err) {
    if (!loaded_) { err = "DFlash2 not loaded"; return false; }
    if (rows <= 0) return true;
    if (!hidden_out_dev) { err = "DFlash2 hidden projection output is null"; return false; }
    const int kInDim = tap_width();
    for (int off = 0; off < rows; off += kCommitChunk) {
        const int chunk = std::min(kCommitChunk, rows - off);
        const float* in_ptr = captured_dev + static_cast<size_t>(off) * kInDim;
        float* out_ptr = hidden_out_dev + static_cast<size_t>(off) * cfg_.hidden_size;
        kernels::launch_gemm(TensorType::UKA_Q8, w_fc_, in_ptr, d_c_proj_, chunk, cfg_.hidden_size, kInDim, ps);
        kernels::launch_rms_norm_grouped(d_c_proj_, w_hidden_norm_, out_ptr, cfg_.hidden_size, chunk, 1, rms_eps_, ps);
    }
    return true;
}

bool DFlash2Drafter::commit_context_remapped_hidden(const float* hidden_dev, int rows,
                                                    int write_start_pos, int rope_start_pos,
                                                    hipStream_t ps, std::string& err) {
    if (!loaded_) { err = "DFlash2 not loaded"; return false; }
    if (rows <= 0) return true;
    if (!hidden_dev) { err = "DFlash2 hidden projection input is null"; return false; }
    for (int off = 0; off < rows; off += kCommitChunk) {
        const int chunk = std::min(kCommitChunk, rows - off);
        const float* in_ptr = hidden_dev + static_cast<size_t>(off) * cfg_.hidden_size;
        for (int l = 0; l < cfg_.num_layers; ++l) {
            kernels::launch_gemm(TensorType::UKA_Q8, layers_[l].k_proj, in_ptr, d_c_k_, chunk, cfg_.num_key_value_heads * cfg_.head_dim, cfg_.hidden_size, ps);
            kernels::launch_gemm(TensorType::UKA_Q8, layers_[l].v_proj, in_ptr, d_c_v_, chunk, cfg_.num_key_value_heads * cfg_.head_dim, cfg_.hidden_size, ps);
            kernels::launch_dflash2_context_kv_write(
                d_c_k_, d_c_v_, layers_[l].k_norm, layers_[l].ring_k, layers_[l].ring_v,
                chunk, write_start_pos + off, cfg_.num_key_value_heads, cfg_.head_dim,
                cfg_.sliding_window, rope_theta_, rms_eps_, ps, rope_start_pos + off);
        }
    }
    return true;
}

bool DFlash2Drafter::project_context_kv(const float* hidden_dev, int rows, int start_pos, int capacity_rows,
                                        float* kv_cache_dev, hipStream_t ps, std::string& err) {
    if (!loaded_) { err = "DFlash2 not loaded"; return false; }
    if (rows <= 0) return true;
    if (!hidden_dev || !kv_cache_dev) { err = "DFlash2 projected KV cache input/output is null"; return false; }
    if (start_pos < 0 || start_pos + rows > capacity_rows) {
        err = "DFlash2 projected KV cache range is outside its capacity";
        return false;
    }
    const int width = cfg_.num_key_value_heads * cfg_.head_dim;
    for (int off = 0; off < rows; off += kCommitChunk) {
        const int chunk = std::min(kCommitChunk, rows - off);
        const float* in_ptr = hidden_dev + static_cast<size_t>(off) * cfg_.hidden_size;
        for (int l = 0; l < cfg_.num_layers; ++l) {
            kernels::launch_gemm(TensorType::UKA_Q8, layers_[l].k_proj, in_ptr, d_c_k_, chunk, width, cfg_.hidden_size, ps);
            kernels::launch_gemm(TensorType::UKA_Q8, layers_[l].v_proj, in_ptr, d_c_v_, chunk, width, cfg_.hidden_size, ps);
            float* dst = kv_cache_dev + (static_cast<size_t>(l) * capacity_rows + start_pos + off) * 2 * width;
            kernels::launch_dflash2_store_projected_kv(d_c_k_, d_c_v_, dst, chunk, width, ps);
        }
    }
    return true;
}

bool DFlash2Drafter::commit_context_remapped_cached_kv(const float* kv_cache_dev, int source_start_pos, int rows,
                                                       int capacity_rows, int write_start_pos, int rope_start_pos,
                                                       hipStream_t ps, std::string& err) {
    if (!loaded_) { err = "DFlash2 not loaded"; return false; }
    if (rows <= 0) return true;
    if (!kv_cache_dev) { err = "DFlash2 projected KV cache is null"; return false; }
    if (source_start_pos < 0 || source_start_pos + rows > capacity_rows) {
        err = "DFlash2 projected KV read range is outside its capacity";
        return false;
    }
    const int width = cfg_.num_key_value_heads * cfg_.head_dim;
    for (int l = 0; l < cfg_.num_layers; ++l) {
        const float* base = kv_cache_dev + (static_cast<size_t>(l) * capacity_rows + source_start_pos) * 2 * width;
        kernels::launch_dflash2_context_kv_write(
            base, base + width, layers_[l].k_norm, layers_[l].ring_k, layers_[l].ring_v,
            rows, write_start_pos, cfg_.num_key_value_heads, cfg_.head_dim,
            cfg_.sliding_window, rope_theta_, rms_eps_, ps, rope_start_pos, 2 * width);
    }
    return true;
}

// Shared draft forward: fills h_sel_->{cands,unary,edges,lse} after a single
// block-diffusion pass over k positions (anchor + mask rows). Both
// draft_block (greedy lattice walk) and draft_marginals (true per-position
// marginals for DForkTree) consume the same selector output.
bool DFlash2Drafter::submit_draft_(int k, int base_pos, int32_t anchor_id,
                                hipStream_t ps, std::string& err) {
    if (anchor_id < 0 || anchor_id >= vocab_size_) {
        err = "DFlash2 anchor is outside the target vocabulary";
        return false;
    }
    const int B = (k <= 7) ? 8 : 16;
    h_sel_->blk_toks[0] = anchor_id;
    for (int i = 1; i < B; ++i) h_sel_->blk_toks[i] = static_cast<int32_t>(cfg_.mask_token_id);
    h_sel_->base_pos  = base_pos;
    h_sel_->anchor_id = static_cast<uint32_t>(anchor_id);

    hipError_t lm_st = hipSuccess;
    auto record_draft = [&](hipStream_t s) {
        const bool q8_trunk = d_head_q_ && B == 8 && !std::getenv("UKA_DFLASH2_F32_TRUNK");
        auto projection = [&](const void* weights, const float* input, float* output, int N, int K) {
            if (q8_trunk && N > 512) {
                kernels::launch_dflash2_q8_quantize(input, d_head_q_, d_head_scale_, B, K, s);
                kernels::launch_dflash2_q8_gemm(weights, d_head_q_, d_head_scale_, output, B, N, K, s);
            } else {
                kernels::launch_gemm(TensorType::UKA_Q8, weights, input, output, B, N, K, s);
            }
        };
        auto shared_projection2 = [&](const void* weights0, const void* weights1,
                                      const float* input, float* output0, float* output1,
                                      int N, int K) {
            if (q8_trunk) {
                kernels::launch_dflash2_q8_quantize(input, d_head_q_, d_head_scale_, B, K, s);
                kernels::launch_dflash2_q8_gemm(weights0, d_head_q_, d_head_scale_, output0, B, N, K, s);
                kernels::launch_dflash2_q8_gemm(weights1, d_head_q_, d_head_scale_, output1, B, N, K, s);
            } else {
                kernels::launch_gemm(TensorType::UKA_Q8, weights0, input, output0, B, N, K, s);
                kernels::launch_gemm(TensorType::UKA_Q8, weights1, input, output1, B, N, K, s);
            }
        };
        // 1. Embed anchor + (B-1) mask tokens -> initial RMSNorm
        if (main_embd_type_ == TensorType::MIX1) {
            const auto& embedding = *static_cast<const mix::Runtime::Projection*>(main_embd_q8_0_);
            embedding.runtime->embed(embedding.matrix, d_sel_->blk_toks, 0, d_hid_[0], B,
                                     cfg_.hidden_size, 1, s);
        } else if (main_embd_bf16_) {
            launch_exl3_embed_batch(main_embd_bf16_, d_sel_->blk_toks, d_hid_[0], B, cfg_.hidden_size, s);
        } else {
            if (main_embd_type_ == TensorType::Q5_K) {
                kernels::launch_embed_q5_k_batch(main_embd_q8_0_, d_sel_->blk_toks, d_hid_[0], B, cfg_.hidden_size, s);
            } else {
                kernels::launch_embed_q8_0_batch(main_embd_q8_0_, d_sel_->blk_toks, d_hid_[0], B, cfg_.hidden_size, s);
            }
        }
        kernels::launch_rms_norm_grouped(d_hid_[0], layers_[0].input_norm, d_norm_, cfg_.hidden_size, B, 1, rms_eps_, s);

        // 2. 5-layer Non-causal Sliding-Window Draft Transformer with 2-tap Dynamic Conv
        for (int l = 0; l < cfg_.num_layers; ++l) {
            const int cur = l & 1;
            const int nxt = cur ^ 1;
            const auto& lw = layers_[l];

            // Attention sublayer
            projection(lw.attn_conv_proj, d_norm_, d_dyn_, cfg_.conv_width(), cfg_.hidden_size);
            kernels::launch_dflash2_conv_pre(d_norm_, d_dyn_, lw.attn_conv_base, d_conv_, B, cfg_.hidden_size, s);
            if (q8_trunk) {
                kernels::launch_dflash2_q8_quantize(d_conv_, d_head_q_, d_head_scale_, B, cfg_.hidden_size, s);
                kernels::launch_dflash2_q8_gemm(lw.q_proj, d_head_q_, d_head_scale_, d_q_, B,
                                                cfg_.num_attention_heads * cfg_.head_dim, cfg_.hidden_size, s);
                kernels::launch_dflash2_q8_gemm(lw.k_proj, d_head_q_, d_head_scale_, d_k_, B,
                                                cfg_.num_key_value_heads * cfg_.head_dim, cfg_.hidden_size, s);
                kernels::launch_dflash2_q8_gemm(lw.v_proj, d_head_q_, d_head_scale_, d_v_, B,
                                                cfg_.num_key_value_heads * cfg_.head_dim, cfg_.hidden_size, s);
            } else {
                kernels::launch_gemm(TensorType::UKA_Q8, lw.q_proj, d_conv_, d_q_, B, cfg_.num_attention_heads * cfg_.head_dim, cfg_.hidden_size, s);
                kernels::launch_gemm(TensorType::UKA_Q8, lw.k_proj, d_conv_, d_k_, B, cfg_.num_key_value_heads * cfg_.head_dim, cfg_.hidden_size, s);
                kernels::launch_gemm(TensorType::UKA_Q8, lw.v_proj, d_conv_, d_v_, B, cfg_.num_key_value_heads * cfg_.head_dim, cfg_.hidden_size, s);
            }
            kernels::launch_dflash2_qkv_prepare(d_q_, d_k_, d_v_, lw.q_norm, lw.k_norm,
                                                d_q_fp16_, d_k_blk_, d_v_blk_,
                                                B, &d_sel_->base_pos, cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.head_dim, rope_theta_, rms_eps_, s);
            kernels::launch_dflash2_attn(d_q_fp16_, lw.ring_k, lw.ring_v, d_k_blk_, d_v_blk_, d_attn_out_,
                                         B, &d_sel_->base_pos, cfg_.num_attention_heads, cfg_.num_key_value_heads, cfg_.head_dim, cfg_.sliding_window, cfg_.causal, s, d_attn_splits_, packed_ring_mode_);
            projection(lw.o_proj, d_attn_out_, d_proj_, cfg_.hidden_size, cfg_.num_attention_heads * cfg_.head_dim);
            kernels::launch_dflash2_conv_post_rms(d_proj_, d_dyn_, lw.attn_conv_base, d_hid_[cur], lw.post_attn_norm,
                                                  d_res_, d_norm_, B, cfg_.hidden_size, rms_eps_, s);

            // MLP sublayer
            projection(lw.mlp_conv_proj, d_norm_, d_dyn_, cfg_.conv_width(), cfg_.hidden_size);
            kernels::launch_dflash2_conv_pre(d_norm_, d_dyn_, lw.mlp_conv_base, d_conv_, B, cfg_.hidden_size, s);
            shared_projection2(lw.gate_proj, lw.up_proj, d_conv_, d_gate_, d_up_,
                               cfg_.intermediate_size, cfg_.hidden_size);
            kernels::launch_swiglu(d_gate_, d_up_, d_gate_, B * cfg_.intermediate_size, s);
            projection(lw.down_proj, d_gate_, d_proj_, cfg_.hidden_size, cfg_.intermediate_size);
            const float* next_norm_w = (l + 1 < cfg_.num_layers) ? layers_[l + 1].input_norm : w_final_norm_;
            float* next_norm_out     = (l + 1 < cfg_.num_layers) ? d_norm_ : d_final_;
            kernels::launch_dflash2_conv_post_rms(d_proj_, d_dyn_, lw.mlp_conv_base, d_res_, next_norm_w,
                                                  d_hid_[nxt], next_norm_out, B, cfg_.hidden_size, rms_eps_, s);
        }

        // 3. Shared Main LM Head (or cjk64k Gathered Head!) + Rank-256 Pairwise Candidate Selector on rows [1 .. k]
        const float* final_k = d_final_ + cfg_.hidden_size;
        if (main_out_exl3_.valid()) {
            kernels::launch_f32_to_fp16_batch(final_k, d_lm_x_fp16_, k * cfg_.hidden_size, s);
            auto xf  = reinterpret_cast<const _Float16*>(d_lm_x_fp16_);
            auto xr  = reinterpret_cast<_Float16*>(d_lm_xr_);
            // Draft logits only steer candidate proposals (verify argmax is
            // unchanged), so the accepted token stream is unaffected. The
            // UKA_DRAFTER_FAST=0 uses K-split=4; the default unsplit
            // multi-row kernel shares each decoded trellis tile across rows.
            if (k < 8) {
                lm_st = env_flag_default_on(std::getenv("UKA_DRAFTER_FAST"))
                    ? launch_exl3_gemv_f16_rows(main_out_exl3_, xf, d_logits_, k, s)
                    : launch_exl3_gemv_f16_sp(main_out_exl3_, xf, d_logits_, xr, k, 4, s);
            } else {
                lm_st = launch_exl3_gemm_wmma(main_out_exl3_, xf, d_logits_, xr, k, s);
            }
        } else if (main_out_type_ == TensorType::MIX1) {
            const auto& head = *static_cast<const mix::Runtime::Projection*>(active_out_ptr_);
            head.runtime->project(head.matrix, final_k, d_logits_, k, active_vocab_, cfg_.hidden_size, s);
        } else if (d_head_q_ && main_out_type_ == TensorType::UKA_Q8) {
            kernels::launch_dflash2_q8_head(active_out_ptr_, final_k, d_logits_, d_head_q_,
                                            d_head_scale_, k, active_vocab_, cfg_.hidden_size, s);
        } else {
            kernels::launch_gemm(main_out_type_, active_out_ptr_, final_k, d_logits_, k, active_vocab_, cfg_.hidden_size, s);
        }
        kernels::launch_gemm(TensorType::UKA_Q8, w_sel_proj_, final_k, d_sel_hid_, k, cfg_.selector_rank, cfg_.hidden_size, s);
        kernels::launch_dflash2_select(d_logits_, d_sel_hid_, w_pred_cb_, w_succ_cb_,
                                       d_part_ids_, d_part_vals_,
                                       d_sel_->cands, d_sel_->unary, d_sel_->edges,
                                       k, active_vocab_, vocab_size_, &d_sel_->anchor_id,
                                       d_row_to_tok_, ban_mask_dev_, ban_penalty_, s);
        // Softmax normalizer for true per-position marginals (DForkTree only —
        // skipped for the cjk64k gathered vocab where the logits cover a subset).
        if (!d_row_to_tok_) {
            kernels::launch_dflash2_lse(d_logits_, d_sel_->lse, k, active_vocab_,
                                       ban_mask_dev_, ban_penalty_, s,
                                       d_attn_splits_ ? d_part_vals_ : nullptr);
        }
    };

    if (!draft_graphs_[k] && std::getenv("UKA_NO_GRAPH") == nullptr) {
        hipGraph_t g = nullptr;
        if (hipStreamBeginCapture(ps, hipStreamCaptureModeThreadLocal) == hipSuccess) {
            record_draft(ps);
            if (hipStreamEndCapture(ps, &g) == hipSuccess && g) {
                hipGraphInstantiate(&draft_graphs_[k], g, nullptr, nullptr, 0);
                hipGraphDestroy(g);
            }
        }
    }

    if (draft_graphs_[k]) {
        lm_st = hipGraphLaunch(draft_graphs_[k], ps);
    } else {
        record_draft(ps);
    }

    if (main_embd_type_ == TensorType::MIX1) {
        const auto& embedding = *static_cast<const mix::Runtime::Projection*>(main_embd_q8_0_);
        if (!embedding.runtime->check(err)) return false;
    }
    const auto status = lm_st == hipSuccess ? hipEventRecord(ev_done_, ps) : lm_st;
    if (status != hipSuccess) {
        hipStreamSynchronize(ps);
        err = std::string("DFlash2 draft submission failed: ") + hipGetErrorString(status);
        return false;
    }
    return true;
}

bool DFlash2Drafter::wait_draft_(int k, std::string& err) {
    hipError_t status;
    while ((status = hipEventQuery(ev_done_)) == hipErrorNotReady) _mm_pause();
    if (status != hipSuccess) {
        err = std::string("DFlash2 draft forward failed: ") + hipGetErrorString(status);
        return false;
    }
    if (std::any_of(h_sel_->cands, h_sel_->cands + k * 16, [this](uint32_t token) {
            return token >= static_cast<uint32_t>(vocab_size_);
        })) {
        err = "DFlash2 selector returned a candidate outside the target vocabulary";
        return false;
    }
    return true;
}

bool DFlash2Drafter::run_draft_forward_(int k, int base_pos, int32_t anchor_id,
                                        hipStream_t ps, std::string& err) {
    return submit_draft_(k, base_pos, anchor_id, ps, err) && wait_draft_(k, err);
}

bool DFlash2Drafter::draft_block(
    int k,
    int base_pos,
    int32_t anchor_id,
    std::vector<int32_t>& out_drafts,
    std::vector<float>& out_confidences,
    hipStream_t ps,
    std::string& err,
    float draft_temp,
    std::mt19937_64* rng,
    double* out_q_probs,
    int32_t* out_q_toks) {
    if (!loaded_) { err = "DFlash2 not loaded"; return false; }
    if (k < 1 || k > max_draft_tokens()) { err = "Invalid DFlash2 draft count"; return false; }
    if (!run_draft_forward_(k, base_pos, anchor_id, ps, err)) return false;

    // 4. Path Selection over Top-16 Candidate Lattice (10 us on CPU!).
    //    draft_temp <= 0: greedy argmax walk (deterministic proposal, q = 1).
    //    draft_temp > 0:  sample each position from the tempered candidate
    //    distribution q'_j ∝ exp(score_j / draft_temp); the realized
    //    (conditioned on the already-drawn prefix via `edges`) proposal
    //    probabilities go to out_q_* for exact min(1, p/q') verification.
    const bool stochastic = (draft_temp > 0.0f && rng != nullptr);
    out_drafts.resize(k);
    out_confidences.resize(k);
    int pred_idx = 0;
    for (int pos = 0; pos < k; ++pos) {
        const uint32_t* pos_cands = h_sel_->cands + pos * 16;
        const float*    pos_unary = h_sel_->unary + pos * 16;
        const float*    pos_edges = h_sel_->edges + (pos * 16 + pred_idx) * 16;
        float scores[16];
        int best_j = 0;
        float best_s = -1e30f;
        for (int j = 0; j < 16; ++j) {
            scores[j] = pos_unary[j] + pos_edges[j];
            if (scores[j] > best_s || (scores[j] == best_s && pos_cands[j] < pos_cands[best_j])) {
                best_s = scores[j];
                best_j = j;
            }
        }
        if (stochastic) {
            double w[16];
            spec::tempered_probs(scores, 16, double(draft_temp), w);
            double sum = 0.0;
            for (int j = 0; j < 16; ++j) sum += w[j];
            const int j = spec::categorical(w, 16, sum, *rng);
            if (out_q_probs && out_q_toks) {
                for (int t = 0; t < 16; ++t) {
                    out_q_toks[pos * 16 + t]  = static_cast<int32_t>(pos_cands[t]);
                    out_q_probs[pos * 16 + t] = w[t];
                }
            }
            out_drafts[pos]      = static_cast<int32_t>(pos_cands[j]);
            out_confidences[pos] = static_cast<float>(w[j]);
            pred_idx = j;
            continue;
        }
        double mass = 0.0;
        for (int j = 0; j < 16; ++j) mass += std::exp(double(scores[j] - best_s));
        out_drafts[pos] = static_cast<int32_t>(pos_cands[best_j]);
        out_confidences[pos] = (mass > 0.0) ? static_cast<float>(1.0 / mass) : 0.0f;
        pred_idx = best_j;
    }
    return true;
}

bool DFlash2Drafter::pre_capture_per_N(int32_t anchor, hipStream_t stream, std::string& err,
                                      std::span<const int> nodes, bool require_graphs) {
    if (std::getenv("UKA_NO_GRAPH")) return true;
    if (d_row_to_tok_) { err = "Tree EVICT requires the full-vocab head"; return false; }
    for (int n : nodes) {
        const int k = n - 1;
        // Node budgets can exceed the checkpoint's block depth (notably the
        // 35B block_size=8 drafter). Those depths are unreachable after the
        // speculative-step clamp, so only capture valid draft lengths here.
        if (k < 1 || k > max_draft_tokens()) continue;
        if (!draft_graphs_[k] && !run_draft_forward_(k, 0, anchor, stream, err)) return false;
        if (require_graphs && !draft_graphs_[k]) {
            err = "DFlash2 failed to pre-capture the draft graph for k=" + std::to_string(k);
            return false;
        }
    }
    return true;
}

bool DFlash2Drafter::draft_marginals(
    int k,
    int base_pos,
    int32_t anchor_id,
    int32_t* out_toks,
    float* out_probs,
    hipStream_t ps,
    std::string& err,
    const float** out_edges) {
    return begin_draft_marginals(k, base_pos, anchor_id, ps, err) &&
           finish_draft_marginals(k, out_toks, out_probs, err, out_edges);
}

bool DFlash2Drafter::begin_draft_marginals(int k, int base_pos, int32_t anchor_id,
                                         hipStream_t stream, std::string& err) {
    if (!loaded_) { err = "DFlash2 not loaded"; return false; }
    if (k < 1 || k > max_draft_tokens()) { err = "Invalid DFlash2 draft count"; return false; }
    if (d_row_to_tok_) { err = "draft_marginals requires the full-vocab head"; return false; }
    return submit_draft_(k, base_pos, anchor_id, stream, err);
}

bool DFlash2Drafter::finish_draft_marginals(int k, int32_t* out_toks, float* out_probs,
                                          std::string& err, const float** out_edges) {
    if (!wait_draft_(k, err)) return false;
    if (out_edges) *out_edges = h_sel_->edges;

    // unary[j] is the ban-adjusted logit of candidate j; lse is the normalizer
    // over the same adjusted logits, so probs[j] is the true marginal q(z).
    for (int pos = 0; pos < k; ++pos) {
        const uint32_t* pos_cands = h_sel_->cands + pos * 16;
        const float*    pos_unary = h_sel_->unary + pos * 16;
        const double    lse       = static_cast<double>(h_sel_->lse[pos]);
        for (int j = 0; j < 16; ++j) {
            out_toks[pos * 16 + j]  = static_cast<int32_t>(pos_cands[j]);
            out_probs[pos * 16 + j] = static_cast<float>(std::exp(static_cast<double>(pos_unary[j]) - lse));
        }
    }
    return true;
}

bool DFlash2Drafter::bind_exl3_main(const uint16_t* embd_bf16, const Exl3Matrix& lm_head, std::string& err) {
    if (!loaded_) { err = "DFlash2 not loaded"; return false; }
    if (!embd_bf16 || !lm_head.valid() || lm_head.cols != cfg_.hidden_size || lm_head.rows != vocab_size_) {
        err = "Invalid EXL3 main-model binding for DFlash2";
        return false;
    }
    hipSetDevice(primary_dev_id_);
    main_embd_bf16_ = embd_bf16;
    main_out_exl3_  = lm_head;
    if ((!d_lm_x_fp16_ && !alloc_dev(d_lm_x_fp16_, size_t(kMaxBlockRows) * cfg_.hidden_size, vram_allocs_, err)) ||
        (!d_lm_xr_     && !alloc_dev(d_lm_xr_,     size_t(kMaxBlockRows) * cfg_.hidden_size, vram_allocs_, err))) {
        return false;
    }
    // Pre-grow the fused-GEMV K-split partials buffer: the draft forward is
    // HIP-graph captured, so the lazy hipMalloc inside moe_buffer() must be
    // settled before capture.
    exl3_moe_reserve(size_t(4) * 8 * lm_head.rows);
    return true;
}

bool DFlash2Drafter::configure_vocab_gather(const std::vector<uint32_t>& token_ids, hipStream_t ps, std::string& err) {
    if (!loaded_) { err = "DFlash2 not loaded"; return false; }
    if (main_out_type_ != TensorType::UKA_Q8) {
        err = "cjk64k vocab gather requires UKA_Q8 main output weights";
        return false;
    }
    const int dst_N = static_cast<int>(token_ids.size());
    if (dst_N < 256 || dst_N >= vocab_size_ || (dst_N % 32) != 0) {
        err = "Invalid gathered vocab size";
        return false;
    }
    hipSetDevice(primary_dev_id_);
    destroy_draft_graphs();
    if (gathered_out_) { hipFree(gathered_out_); gathered_out_ = nullptr; }
    if (d_row_to_tok_) { hipFree(d_row_to_tok_); d_row_to_tok_ = nullptr; }

    const size_t qs_bytes = static_cast<size_t>(dst_N) * cfg_.hidden_size;
    const size_t sc_bytes = static_cast<size_t>(dst_N) * (cfg_.hidden_size / 32) * sizeof(uint16_t);
    if (hipMalloc(&gathered_out_, qs_bytes + sc_bytes) != hipSuccess ||
        hipMalloc(&d_row_to_tok_, static_cast<size_t>(dst_N) * sizeof(uint32_t)) != hipSuccess) {
        if (gathered_out_) { hipFree(gathered_out_); gathered_out_ = nullptr; }
        if (d_row_to_tok_) { hipFree(d_row_to_tok_); d_row_to_tok_ = nullptr; }
        err = "Failed to allocate VRAM for cjk64k gathered LM head";
        return false;
    }
    hipMemcpyAsync(d_row_to_tok_, token_ids.data(), static_cast<size_t>(dst_N) * sizeof(uint32_t), hipMemcpyHostToDevice, ps);
    kernels::launch_gather_uka_q8_rows(main_out_ptr_, vocab_size_, gathered_out_, dst_N, d_row_to_tok_, cfg_.hidden_size, ps);
    hipStreamSynchronize(ps);

    active_out_ptr_ = gathered_out_;
    active_vocab_   = dst_N;
    std::fprintf(stderr, "[uka-dflash2] Enabled cjk64k gathered draft vocab (%d/%d rows, %.1f MiB UKA_Q8)\n",
                 dst_N, vocab_size_, double(qs_bytes + sc_bytes) / (1024.0 * 1024.0));
    return true;
}

} // namespace uka
