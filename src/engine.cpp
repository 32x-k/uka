#include "uka/engine.hpp"
#include "uka/kernels.hpp"
#include "uka/qwen4_kernels.hpp"
#include "uka/quant.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <numeric>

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

template <typename T>
bool alloc_vram(T*& ptr, size_t count, std::vector<void*>& track, std::string& err) {
    void* p = nullptr;
    hipError_t st = hipMalloc(&p, count * sizeof(T));
    if (st != hipSuccess) {
        err = std::string("hipMalloc failed: ") + hipGetErrorString(st);
        return false;
    }
    ptr = static_cast<T*>(p);
    track.push_back(p);
    return true;
}

} // namespace

UkaEngine::~UkaEngine() {
    unload();
}

void UkaEngine::destroy_graphs() {
    if (rt_.primary().id >= 0) hipSetDevice(rt_.primary().id);
    for (auto& g : pre_graphs_) {
        if (g) hipGraphExecDestroy(g);
    }
    pre_graphs_.clear();
    for (auto& g : shared_graphs_) {
        if (g) hipGraphExecDestroy(g);
    }
    shared_graphs_.clear();
    if (lm_graph_) {
        hipGraphExecDestroy(lm_graph_);
        lm_graph_ = nullptr;
    }
    if (ev_primary_) {
        hipEventDestroy(ev_primary_);
        ev_primary_ = nullptr;
    }
    if (ev_helper_ && rt_.has_helper()) {
        hipSetDevice(rt_.helper().id);
        hipEventDestroy(ev_helper_);
        ev_helper_ = nullptr;
        hipSetDevice(rt_.primary().id);
    }
    graphs_ready_ = false;
}

void UkaEngine::load_hot_profile(const std::string& path) {
    profile_path_ = path;
    const size_t n = size_t(model_.config().block_count) * model_.config().expert_count;
    expert_counts_.assign(n, 0);
    std::ifstream f(path, std::ios::binary);
    if (f) {
        f.read(reinterpret_cast<char*>(expert_counts_.data()), static_cast<std::streamsize>(n * sizeof(uint64_t)));
        std::fprintf(stderr, "[uka] Loaded hot-expert frequency profile from %s\n", path.c_str());
    }
}

void UkaEngine::save_hot_profile() const {
    if (profile_path_.empty() || expert_counts_.empty()) return;
    std::ofstream f(profile_path_, std::ios::binary | std::ios::trunc);
    if (f) {
        f.write(reinterpret_cast<const char*>(expert_counts_.data()),
                static_cast<std::streamsize>(expert_counts_.size() * sizeof(uint64_t)));
    }
}

void UkaEngine::unload() {
    save_hot_profile();
    destroy_graphs();
    if (h8060_inter_ && rt_.has_helper()) {
        hipSetDevice(rt_.helper().id);
        hipFree(h8060_inter_);
        h8060_inter_ = nullptr;
    }
    if (rt_.primary().id >= 0) {
        hipSetDevice(rt_.primary().id);
        for (void* p : vram_allocs_) hipFree(p);
    }
    vram_allocs_.clear();
    for (void* p : uma_registered_) rt_.unregister_uma_region(p);
    uma_registered_.clear();
    cold_experts_fallback_.free();
    shared_.free();
    layers_.clear();
    gdn_state_.clear();
    gdn_conv_state_.clear();
    k_cache_.clear();
    v_cache_.clear();
    model_.close();
    rt_.shutdown();
}

bool UkaEngine::upload_tensor(const std::string& name, DeviceTensor& dst, std::string& err) {
    const GgufTensor* t = model_.find(name);
    if (!t) {
        err = "Missing required tensor: " + name;
        return false;
    }

    // Optional UKA_Q8 repack (enable via UKA_REPACK_Q8=1; raw Q8_0 already hits 594 GB/s without per-call x-quant)
    const bool do_repack = (std::getenv("UKA_REPACK_Q8") != nullptr) &&
                           (t->type == TensorType::Q8_0) && (t->ndims == 2) &&
                           (name != "token_embd.weight") && ((t->dims[0] & 31) == 0);
    if (do_repack) {
        void* tmp = nullptr;
        void* dst_p = nullptr;
        hipError_t st = hipMalloc(&tmp, t->nbytes);
        if (st != hipSuccess) { err = "hipMalloc(tmp) failed for " + name; return false; }
        st = hipMalloc(&dst_p, t->nbytes);
        if (st != hipSuccess) { hipFree(tmp); err = "hipMalloc(repack) failed for " + name; return false; }
        st = hipMemcpy(tmp, t->ptr, t->nbytes, hipMemcpyHostToDevice);
        if (st != hipSuccess) { hipFree(tmp); hipFree(dst_p); err = "hipMemcpy failed for " + name; return false; }
        kernels::launch_repack_q8_0_to_uka_q8(tmp, dst_p, static_cast<int>(t->dims[1]), static_cast<int>(t->dims[0]), rt_.primary_stream());
        hipStreamSynchronize(rt_.primary_stream());
        hipFree(tmp);
        dst.ptr = dst_p;
        dst.type = TensorType::UKA_Q8;
        dst.nbytes = t->nbytes;
        vram_allocs_.push_back(dst_p);
        return true;
    }

    void* p = nullptr;
    hipError_t st = hipMalloc(&p, t->nbytes);
    if (st != hipSuccess) {
        err = "hipMalloc failed for " + name + ": " + hipGetErrorString(st);
        return false;
    }
    st = hipMemcpy(p, t->ptr, t->nbytes, hipMemcpyHostToDevice);
    if (st != hipSuccess) {
        hipFree(p);
        err = "hipMemcpy failed for " + name + ": " + hipGetErrorString(st);
        return false;
    }
    dst.ptr = p;
    dst.type = t->type;
    dst.nbytes = t->nbytes;
    vram_allocs_.push_back(p);
    return true;
}

bool UkaEngine::load(const std::string& model_dir, int max_seq, int hot_experts_per_layer, std::string& err) {
    unload();
    max_seq_ = max_seq;
    hot_per_layer_ = hot_experts_per_layer;

    if (!rt_.init(err)) return false;
    std::fprintf(stderr, "[uka] Primary: %s (%s, %.2f GiB) | Helper: %s (%s)\n",
                 rt_.primary().name.c_str(), rt_.primary().arch.c_str(),
                 rt_.primary().vram_bytes / (1024.0 * 1024.0 * 1024.0),
                 rt_.has_helper() ? rt_.helper().name.c_str() : "none",
                 rt_.has_helper() ? rt_.helper().arch.c_str() : "-");

    if (!tok_.load_from_gguf(model_dir, err)) return false;
    if (!model_.open(model_dir, err)) return false;

    const auto& cfg = model_.config();
    const int H = static_cast<int>(cfg.embedding_length);
    const int FFN = static_cast<int>(cfg.expert_ffn_length);
    const int hc = static_cast<int>(cfg.hc_count);
    const int hc_dim = H * hc;
    const int n_layers = static_cast<int>(cfg.block_count);

    // 1. Upload global & dense layer weights + Hot Experts to R9700 VRAM FIRST
    //    (before hipHostRegister for 8060S, so hipMemcpyHostToDevice sees pure host pointers).
    hipSetDevice(rt_.primary().id);
    if (!upload_tensor("token_embd.weight", w_token_embd_, err) ||
        !upload_tensor("output_hc_norm.weight", w_out_hc_norm_, err) ||
        !upload_tensor("output_hc_down.weight", w_out_hc_down_, err) ||
        !upload_tensor("output_hc_up.weight", w_out_hc_up_, err) ||
        !upload_tensor("output.weight", w_output_, err)) {
        return false;
    }

    const GgufTensor* ple_t = model_.find("per_layer_token_embd.weight");
    if (!ple_t) { err = "Missing per_layer_token_embd.weight"; return false; }
    ple_table_host_ = ple_t->ptr;

    layers_.resize(n_layers);
    gdn_state_.assign(n_layers, nullptr);
    gdn_conv_state_.assign(n_layers, nullptr);
    k_cache_.assign(n_layers, nullptr);
    v_cache_.assign(n_layers, nullptr);
    load_hot_profile("/path/to/projects/uka/qwen38_hot.bin");

    std::fprintf(stderr, "[uka] Uploading %d layers to R9700 VRAM (hot_experts/layer=%d)...\n",
                 n_layers, hot_per_layer_);
    std::fflush(stderr);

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
            return false;
        }

        if (lw.is_qsa) {
            if (!upload_tensor(pfx + "attn_q.weight", lw.attn_q, err) ||
                !upload_tensor(pfx + "attn_k.weight", lw.attn_k, err) ||
                !upload_tensor(pfx + "attn_v.weight", lw.attn_v, err) ||
                !upload_tensor(pfx + "attn_q_norm.weight", lw.attn_q_norm, err) ||
                !upload_tensor(pfx + "attn_k_norm.weight", lw.attn_k_norm, err) ||
                !upload_tensor(pfx + "attn_output.weight", lw.attn_output, err)) {
                return false;
            }
            const size_t kv_elems = size_t(cfg.head_count_kv) * max_seq_ * cfg.key_length;
            if (!alloc_vram(k_cache_[l], kv_elems, vram_allocs_, err) ||
                !alloc_vram(v_cache_[l], kv_elems, vram_allocs_, err)) {
                return false;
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
                return false;
            }
            const size_t st_elems = size_t(cfg.ssm_state_size) * cfg.ssm_time_step_rank * cfg.ssm_state_size;
            const size_t cv_elems = size_t(10240) * (cfg.ssm_conv_kernel - 1);
            if (!alloc_vram(gdn_state_[l], st_elems, vram_allocs_, err) ||
                !alloc_vram(gdn_conv_state_[l], cv_elems, vram_allocs_, err)) {
                return false;
            }
        }

        if (l == 1) {
            lw.has_ple = true;
            if (!upload_tensor(pfx + "ple_key.weight", lw.ple_key, err) ||
                !upload_tensor(pfx + "ple_value.weight", lw.ple_value, err) ||
                !upload_tensor(pfx + "ple_norm_key.weight", lw.ple_norm_key, err) ||
                !upload_tensor(pfx + "ple_norm_query.weight", lw.ple_norm_query, err) ||
                !upload_tensor(pfx + "ple_norm_conv.weight", lw.ple_norm_conv, err) ||
                !upload_tensor(pfx + "ple_conv1d.weight", lw.ple_conv1d, err)) {
                return false;
            }
            if (!alloc_vram(ple_hist_dev_, size_t(hc_dim) * 9, vram_allocs_, err)) return false;
        }

        // Routed experts metadata + upload hot subset to R9700 VRAM
        const GgufTensor* tg = model_.find(pfx + "ffn_gate_exps.weight");
        const GgufTensor* tu = model_.find(pfx + "ffn_up_exps.weight");
        const GgufTensor* td = model_.find(pfx + "ffn_down_exps.weight");
        if (!tg || !tu || !td) { err = "Missing routed expert tensors at layer " + std::to_string(l); return false; }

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
        const int n_hot = std::min<int>(hot_per_layer_, static_cast<int>(cfg.expert_count));
        if (n_hot > 0) {
            // Pick top-n_hot experts by observed routing frequency (falls back to 0..n_hot-1 on first run)
            std::vector<int> order(cfg.expert_count);
            std::iota(order.begin(), order.end(), 0);
            const uint64_t* lcounts = expert_counts_.data() + size_t(l) * cfg.expert_count;
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                return lcounts[a] > lcounts[b];
            });

            const size_t hg_bytes = size_t(n_hot) * lw.exp_gate_stride;
            const size_t hu_bytes = size_t(n_hot) * lw.exp_up_stride;
            const size_t hd_bytes = size_t(n_hot) * lw.exp_down_stride;
            hipMalloc(&lw.hot_gate_vram, hg_bytes);
            hipMalloc(&lw.hot_up_vram,   hu_bytes);
            hipMalloc(&lw.hot_down_vram, hd_bytes);
            vram_allocs_.push_back(lw.hot_gate_vram);
            vram_allocs_.push_back(lw.hot_up_vram);
            vram_allocs_.push_back(lw.hot_down_vram);
            for (int slot = 0; slot < n_hot; ++slot) {
                const int eid = order[slot];
                lw.hot_slot[eid] = slot;
                hipMemcpy(static_cast<uint8_t*>(lw.hot_gate_vram) + size_t(slot) * lw.exp_gate_stride,
                          tg->ptr + size_t(eid) * lw.exp_gate_stride, lw.exp_gate_stride, hipMemcpyHostToDevice);
                hipMemcpy(static_cast<uint8_t*>(lw.hot_up_vram)   + size_t(slot) * lw.exp_up_stride,
                          tu->ptr + size_t(eid) * lw.exp_up_stride,   lw.exp_up_stride,   hipMemcpyHostToDevice);
                hipMemcpy(static_cast<uint8_t*>(lw.hot_down_vram) + size_t(slot) * lw.exp_down_stride,
                          td->ptr + size_t(eid) * lw.exp_down_stride, lw.exp_down_stride, hipMemcpyHostToDevice);
            }
        }
    }

    // 2. Register ONLY the routed-expert byte range of each shard for 8060S zero-copy UMA direct read.
    if (rt_.has_helper()) {
        hipSetDevice(rt_.helper().id);
        const size_t n_shards = model_.shards().size();
        std::vector<uint64_t> min_off(n_shards, UINT64_MAX);
        std::vector<uint64_t> max_end(n_shards, 0);
        for (const auto& [name, t] : model_.tensors()) {
            if (name.find("_exps.weight") == std::string::npos) continue;
            min_off[t.shard_idx] = std::min(min_off[t.shard_idx], t.data_offset);
            max_end[t.shard_idx] = std::max(max_end[t.shard_idx], t.data_offset + t.nbytes);
        }

        std::vector<void*> shard_reg_host(n_shards, nullptr);
        std::vector<void*> shard_reg_dev1(n_shards, nullptr);
        constexpr uint64_t kPage = 4096;
        for (size_t s = 0; s < n_shards; ++s) {
            if (min_off[s] >= max_end[s]) continue;
            const auto& sh = model_.shards()[s];
            const uint64_t reg_beg = min_off[s] & ~(kPage - 1);
            const uint64_t reg_end = std::min<uint64_t>(sh.size, (max_end[s] + kPage - 1) & ~(kPage - 1));
            const size_t reg_len = static_cast<size_t>(reg_end - reg_beg);
            void* reg_ptr = static_cast<uint8_t*>(sh.base) + reg_beg;
            std::fprintf(stderr, "[uka] Pinning shard %zu experts for 8060S UMA (%.2f GiB)...\n",
                         s, reg_len / (1024.0 * 1024.0 * 1024.0));
            std::fflush(stderr);
            if (!rt_.register_uma_region(reg_ptr, reg_len, err)) {
                return false;
            }
            void* dev_p = nullptr;
            hipError_t gst = hipHostGetDevicePointer(&dev_p, reg_ptr, 0);
            if (gst != hipSuccess || !dev_p) {
                err = std::string("hipHostGetDevicePointer failed for shard: ") + hipGetErrorString(gst);
                return false;
            }
            uma_registered_.push_back(reg_ptr);
            shard_reg_host[s] = reg_ptr;
            shard_reg_dev1[s] = dev_p;
        }
        // Remap every layer's cold expert pointer to 8060S device virtual address
        auto to_dev1 = [&](const GgufTensor* t) -> const void* {
            const uint32_t s = t->shard_idx;
            const uintptr_t off = reinterpret_cast<uintptr_t>(t->ptr) - reinterpret_cast<uintptr_t>(shard_reg_host[s]);
            return static_cast<const uint8_t*>(shard_reg_dev1[s]) + off;
        };
        for (int l = 0; l < n_layers; ++l) {
            std::string pfx = "blk." + std::to_string(l) + ".";
            layers_[l].cold_gate_base = to_dev1(model_.find(pfx + "ffn_gate_exps.weight"));
            layers_[l].cold_up_base   = to_dev1(model_.find(pfx + "ffn_up_exps.weight"));
            layers_[l].cold_down_base = to_dev1(model_.find(pfx + "ffn_down_exps.weight"));
        }
        std::fprintf(stderr, "[uka] 8060S UMA zero-copy expert registration succeeded (0 B RAM copy, PLE excluded)\n");
        std::fflush(stderr);
        hipSetDevice(rt_.primary().id);
    }

    // 3. Allocate R9700 scratch buffers
    if (!alloc_vram(d_x_q8_, 10240, vram_allocs_, err) ||
        !alloc_vram(d_x_d_,  10240 / 32, vram_allocs_, err) ||
        !alloc_vram(d_R_, hc_dim, vram_allocs_, err) ||
        !alloc_vram(d_xn_, hc_dim, vram_allocs_, err) ||
        !alloc_vram(d_lo_, cfg.hc_low_rank, vram_allocs_, err) ||
        !alloc_vram(d_gate_hc_, hc_dim, vram_allocs_, err) ||
        !alloc_vram(d_mixed_, H, vram_allocs_, err) ||
        !alloc_vram(d_block_out_, H, vram_allocs_, err) ||
        !alloc_vram(d_inject_, hc, vram_allocs_, err) ||
        !alloc_vram(d_qkv_, 10240, vram_allocs_, err) ||
        !alloc_vram(d_h_, 10240, vram_allocs_, err) ||
        !alloc_vram(d_z_, cfg.ssm_inner_size, vram_allocs_, err) ||
        !alloc_vram(d_y_, cfg.ssm_inner_size, vram_allocs_, err) ||
        !alloc_vram(d_alpha_, cfg.ssm_time_step_rank, vram_allocs_, err) ||
        !alloc_vram(d_beta_, cfg.ssm_time_step_rank, vram_allocs_, err) ||
        !alloc_vram(d_gdn_gate_, cfg.ssm_time_step_rank, vram_allocs_, err) ||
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
        !alloc_vram(d_x_fp16_, H, vram_allocs_, err) ||
        !alloc_vram(d_sh_gate_, FFN, vram_allocs_, err) ||
        !alloc_vram(d_sh_up_, FFN, vram_allocs_, err) ||
        !alloc_vram(d_sh_out_, H, vram_allocs_, err) ||
        !alloc_vram(d_hot_inter_, cfg.expert_used_count * FFN, vram_allocs_, err) ||
        !alloc_vram(d_hot_out_, H, vram_allocs_, err) ||
        !alloc_vram(d_logits_, tok_.vocab_size(), vram_allocs_, err)) {
        return false;
    }

    // 4. Allocate 8060S scratch
    if (rt_.has_helper()) {
        hipSetDevice(rt_.helper().id);
        hipMalloc(&h8060_inter_, size_t(cfg.expert_used_count) * FFN * sizeof(float));
        hipSetDevice(rt_.primary().id);
    }

    // 5. Single coherent pinned SharedBuffer for zero-copy R9700 <-> 8060S <-> CPU exchange
    if (!shared_.alloc(64 * 1024, err)) return false;
    hipSetDevice(rt_.primary().id);
    hipHostGetDevicePointer(&shared_dev0_, shared_.host_ptr, 0);
    if (rt_.has_helper()) {
        hipSetDevice(rt_.helper().id);
        hipHostGetDevicePointer(&shared_dev1_, shared_.host_ptr, 0);
        hipSetDevice(rt_.primary().id);
    }
    uint8_t* sp = static_cast<uint8_t*>(shared_.host_ptr);
    auto take = [&](size_t bytes) -> void* {
        void* p = sp;
        sp += (bytes + 63) & ~size_t(63);
        return p;
    };
    s_x_fp16_        = static_cast<__half*>(take(H * sizeof(__half)));
    s_cold_out_      = static_cast<__half*>(take(H * sizeof(__half)));
    s_router_ids_    = static_cast<int32_t*>(take(16 * sizeof(int32_t)));
    s_router_w_      = static_cast<float*>(take(16 * sizeof(float)));
    s_cold_ids_      = static_cast<int32_t*>(take(16 * sizeof(int32_t)));
    s_cold_w_        = static_cast<float*>(take(16 * sizeof(float)));
    s_hot_gate_ptrs_ = static_cast<const void**>(take(16 * sizeof(void*)));
    s_hot_up_ptrs_   = static_cast<const void**>(take(16 * sizeof(void*)));
    s_hot_down_ptrs_ = static_cast<const void**>(take(16 * sizeof(void*)));
    s_hot_w_         = static_cast<float*>(take(16 * sizeof(float)));
    s_ple_emb_host_  = static_cast<float*>(take(H * sizeof(float)));
    s_next_tok_      = static_cast<int32_t*>(take(sizeof(int32_t)));
    s_pos_           = static_cast<int32_t*>(take(sizeof(int32_t)));

    kernels::set_uka_q8_x_scratch(d_x_q8_, d_x_d_);
    reset_state();
    build_graphs();
    std::fprintf(stderr, "[uka] Model ready (HIP Graphs: %s).\n", graphs_ready_ ? "ON" : "OFF");
    return true;
}

void UkaEngine::record_layer_pre(int l, hipStream_t ps) {
    const auto& cfg = model_.config();
    const auto& lw = layers_[l];
    const int H = static_cast<int>(cfg.embedding_length);
    const int hc = static_cast<int>(cfg.hc_count);
    const int hc_dim = H * hc;
    const int hc_lr = static_cast<int>(cfg.hc_low_rank);
    const int k_used = static_cast<int>(cfg.expert_used_count);
    const float eps = cfg.rms_eps;

    if (lw.has_ple) {
        kernels::launch_gemv(lw.ple_key.type,   lw.ple_key.ptr,   d_ple_emb_, d_ple_key_, hc_dim, H, ps);
        kernels::launch_gemv(lw.ple_value.type, lw.ple_value.ptr, d_ple_emb_, d_ple_val_, H,      H, ps);
        kernels::launch_rms_norm_grouped(d_ple_key_, static_cast<const float*>(lw.ple_norm_key.ptr),   d_ple_key_, H, hc, hc, eps, ps);
        kernels::launch_rms_norm_grouped(d_R_,       static_cast<const float*>(lw.ple_norm_query.ptr), d_ple_qry_, H, hc, hc, eps, ps);
        kernels::launch_ple_gate(d_ple_key_, d_ple_qry_, d_ple_g_, H, hc, ps);
        kernels::launch_ple_mul_gate(d_ple_val_, d_ple_g_, d_ple_gated_, H, hc, ps);
        kernels::launch_rms_norm_grouped(d_ple_gated_, static_cast<const float*>(lw.ple_norm_conv.ptr), d_ple_norm_, H, hc, hc, eps, ps);
        kernels::launch_ple_dilated_conv_residual(d_R_, d_ple_gated_, d_ple_norm_, ple_hist_dev_,
                                                  static_cast<const float*>(lw.ple_conv1d.ptr), hc_dim, ps);
        kernels::launch_ple_history_advance(ple_hist_dev_, d_ple_norm_, hc_dim, ps);
    }

    // Half 1: Fused HC read -> GDN or QSA -> HC write
    kernels::launch_rms_norm_grouped(d_R_, static_cast<const float*>(lw.hc_attn_norm.ptr), d_xn_, H, hc, hc, eps, ps);
    if (lw.hc_attn_down.type == TensorType::Q8_0 && lw.hc_attn_up.type == TensorType::Q8_0) {
        kernels::launch_hc_down_silu_q8_0(lw.hc_attn_down.ptr, d_xn_, d_lo_, hc_lr, hc_dim, hc, ps);
        kernels::launch_hc_up_pre_gated_q8_0(lw.hc_attn_up.ptr, d_lo_, d_xn_, d_mixed_, H, hc, hc_lr, ps);
    } else {
        kernels::launch_gemv(lw.hc_attn_down.type, lw.hc_attn_down.ptr, d_xn_, d_lo_,      hc_lr,  hc_dim, ps);
        kernels::launch_gr_down_silu(d_lo_, hc_lr, hc, ps);
        kernels::launch_gemv(lw.hc_attn_up.type,   lw.hc_attn_up.ptr,   d_lo_, d_gate_hc_, hc_dim, hc_lr,  ps);
        kernels::launch_gr_pre_gated(d_xn_, d_gate_hc_, d_mixed_, H, hc, ps);
    }
    kernels::launch_gemv(lw.hc_attn_inject.type, lw.hc_attn_inject.ptr, d_xn_, d_inject_, hc, hc_dim, ps);

    if (lw.is_qsa) {
        const int n_head = static_cast<int>(cfg.head_count);
        const int n_kv   = static_cast<int>(cfg.head_count_kv);
        const int hd     = static_cast<int>(cfg.key_length);
        if (lw.attn_q.type == TensorType::Q8_0 && lw.attn_k.type == TensorType::Q8_0 && lw.attn_v.type == TensorType::Q8_0) {
            kernels::launch_gemv_q8_0_triple(lw.attn_q.ptr, d_q_full_, n_head * 2 * hd,
                                             lw.attn_k.ptr, d_k_raw_,  n_kv * hd,
                                             lw.attn_v.ptr, d_v_raw_,  n_kv * hd, d_mixed_, H, ps);
        } else {
            kernels::launch_gemv(lw.attn_k.type, lw.attn_k.ptr, d_mixed_, d_k_raw_, n_kv * hd, H, ps);
            kernels::launch_gemv(lw.attn_v.type, lw.attn_v.ptr, d_mixed_, d_v_raw_, n_kv * hd, H, ps);
            kernels::launch_gemv(lw.attn_q.type, lw.attn_q.ptr, d_mixed_, d_q_full_, n_head * 2 * hd, H, ps);
        }
        kernels::launch_qsa_k_norm_rope_append(d_k_raw_, d_v_raw_, static_cast<const float*>(lw.attn_k_norm.ptr),
                                               k_cache_[l], v_cache_[l], n_kv, hd, static_cast<int>(cfg.rope_dim),
                                               dev0_ptr(s_pos_), max_seq_, cfg.rope_freq_base, eps, ps);
        kernels::launch_qsa_q_norm_rope(d_q_full_, static_cast<const float*>(lw.attn_q_norm.ptr), d_q_fp16_,
                                        n_head, hd, static_cast<int>(cfg.rope_dim), dev0_ptr(s_pos_), cfg.rope_freq_base, eps, ps);
        kernels::launch_qsa_decode_attn_gated(d_q_fp16_, d_q_full_, k_cache_[l], v_cache_[l], d_attn_out_,
                                              n_head, n_kv, hd, dev0_ptr(s_pos_), max_seq_, 1.0f / std::sqrt(float(hd)), ps);
        kernels::launch_gemv(lw.attn_output.type, lw.attn_output.ptr, d_attn_out_, d_block_out_, H, n_head * hd, ps);
    } else {
        const int S   = static_cast<int>(cfg.ssm_state_size);
        const int h_k = static_cast<int>(cfg.ssm_group_count);
        const int h_v = static_cast<int>(cfg.ssm_time_step_rank);
        const int V   = static_cast<int>(cfg.ssm_inner_size);
        const int qk  = S * h_k;
        if (lw.attn_qkv.type == TensorType::Q8_0 && lw.attn_gate.type == TensorType::Q8_0) {
            kernels::launch_gemv_q8_0_pair(lw.attn_qkv.ptr, d_qkv_, 10240,
                                           lw.attn_gate.ptr, d_z_, V, d_mixed_, H, ps);
        } else {
            kernels::launch_gemv(lw.attn_qkv.type,  lw.attn_qkv.ptr,  d_mixed_, d_qkv_, 10240, H, ps);
            kernels::launch_gemv(lw.attn_gate.type, lw.attn_gate.ptr, d_mixed_, d_z_,   V,     H, ps);
        }
        kernels::launch_gdn_conv_silu_l2(gdn_conv_state_[l], d_qkv_, static_cast<const float*>(lw.ssm_conv1d.ptr),
                                         d_h_, 10240, h_k, S, eps, ps);
        kernels::launch_gdn_fused_ab_gate(static_cast<const float*>(lw.ssm_alpha.ptr),
                                          static_cast<const float*>(lw.ssm_beta.ptr),
                                          static_cast<const float*>(lw.ssm_dt_bias.ptr),
                                          static_cast<const float*>(lw.ssm_a.ptr),
                                          d_mixed_, d_beta_, d_gdn_gate_, h_v, H, ps);
        kernels::launch_gdn_step_out_norm(gdn_state_[l], d_h_, d_h_ + qk, d_h_ + 2 * qk,
                                          d_gdn_gate_, d_beta_, d_z_, static_cast<const float*>(lw.ssm_norm.ptr),
                                          d_y_, h_k, h_v, S, eps, ps);
        kernels::launch_gemv(lw.ssm_out.type,   lw.ssm_out.ptr,   d_y_, d_block_out_, H,     V, ps);
    }

    kernels::launch_gr_write(d_R_, d_block_out_, d_inject_, H, hc, ps);

    // Half 2 pre-MoE: Fused HC read + Router Top-10 + FP16 activation publish
    kernels::launch_rms_norm_grouped(d_R_, static_cast<const float*>(lw.hc_ffn_norm.ptr), d_xn_, H, hc, hc, eps, ps);
    if (lw.hc_ffn_down.type == TensorType::Q8_0 && lw.hc_ffn_up.type == TensorType::Q8_0) {
        kernels::launch_hc_down_silu_q8_0(lw.hc_ffn_down.ptr, d_xn_, d_lo_, hc_lr, hc_dim, hc, ps);
        kernels::launch_hc_up_pre_gated_q8_0(lw.hc_ffn_up.ptr, d_lo_, d_xn_, d_mixed_, H, hc, hc_lr, ps);
    } else {
        kernels::launch_gemv(lw.hc_ffn_down.type, lw.hc_ffn_down.ptr, d_xn_, d_lo_,      hc_lr,  hc_dim, ps);
        kernels::launch_gr_down_silu(d_lo_, hc_lr, hc, ps);
        kernels::launch_gemv(lw.hc_ffn_up.type,   lw.hc_ffn_up.ptr,   d_lo_, d_gate_hc_, hc_dim, hc_lr,  ps);
        kernels::launch_gr_pre_gated(d_xn_, d_gate_hc_, d_mixed_, H, hc, ps);
    }

    kernels::launch_gemv(lw.ffn_gate_inp.type, lw.ffn_gate_inp.ptr, d_mixed_, d_router_logits_,
                         static_cast<int>(cfg.expert_count), H, ps);
    kernels::launch_router_top10(d_router_logits_, dev0_ptr(s_router_ids_), dev0_ptr(s_router_w_),
                                 static_cast<int>(cfg.expert_count), k_used, ps);
    kernels::launch_f32_to_fp16(d_mixed_, d_x_fp16_, H, ps);
    hipMemcpyAsync(s_x_fp16_, d_x_fp16_, H * sizeof(__half), hipMemcpyDeviceToHost, ps);
}

void UkaEngine::record_layer_shared(int l, hipStream_t ps) {
    const auto& cfg = model_.config();
    const auto& lw = layers_[l];
    const int H = static_cast<int>(cfg.embedding_length);
    const int FFN = static_cast<int>(cfg.expert_ffn_length);
    const int hc = static_cast<int>(cfg.hc_count);
    const int hc_dim = H * hc;

    kernels::launch_gemv(lw.hc_ffn_inject.type, lw.hc_ffn_inject.ptr, d_xn_, d_inject_, hc, hc_dim, ps);
    if (lw.ffn_gate_shexp.type == TensorType::Q8_0 && lw.ffn_up_shexp.type == TensorType::Q8_0) {
        kernels::launch_shared_gate_up_swiglu_q8_0(lw.ffn_gate_shexp.ptr, lw.ffn_up_shexp.ptr,
                                                   d_mixed_, d_sh_gate_, FFN, H, ps);
    } else {
        kernels::launch_gemv(lw.ffn_gate_shexp.type, lw.ffn_gate_shexp.ptr, d_mixed_, d_sh_gate_, FFN, H, ps);
        kernels::launch_gemv(lw.ffn_up_shexp.type,   lw.ffn_up_shexp.ptr,   d_mixed_, d_sh_up_,   FFN, H, ps);
        kernels::launch_swiglu(d_sh_gate_, d_sh_up_, d_sh_gate_, FFN, ps);
    }
    kernels::launch_gemv(lw.ffn_down_shexp.type, lw.ffn_down_shexp.ptr, d_sh_gate_, d_sh_out_, H, FFN, ps);
    kernels::launch_shared_gate_scale(d_mixed_, static_cast<const float*>(lw.ffn_gate_inp_shexp.ptr), d_sh_out_, H, ps);
}

void UkaEngine::record_lm_head(hipStream_t ps) {
    const auto& cfg = model_.config();
    const int H = static_cast<int>(cfg.embedding_length);
    const int hc = static_cast<int>(cfg.hc_count);
    const int hc_dim = H * hc;
    const int hc_lr = static_cast<int>(cfg.hc_low_rank);
    const float eps = cfg.rms_eps;

    kernels::launch_rms_norm_grouped(d_R_, static_cast<const float*>(w_out_hc_norm_.ptr), d_xn_, H, hc, hc, eps, ps);
    if (w_out_hc_down_.type == TensorType::Q8_0 && w_out_hc_up_.type == TensorType::Q8_0) {
        kernels::launch_hc_down_silu_q8_0(w_out_hc_down_.ptr, d_xn_, d_lo_, hc_lr, hc_dim, hc, ps);
        kernels::launch_hc_up_pre_gated_q8_0(w_out_hc_up_.ptr, d_lo_, d_xn_, d_mixed_, H, hc, hc_lr, ps);
    } else {
        kernels::launch_gemv(w_out_hc_down_.type, w_out_hc_down_.ptr, d_xn_, d_lo_,      hc_lr,  hc_dim, ps);
        kernels::launch_gr_down_silu(d_lo_, hc_lr, hc, ps);
        kernels::launch_gemv(w_out_hc_up_.type,   w_out_hc_up_.ptr,   d_lo_, d_gate_hc_, hc_dim, hc_lr,  ps);
        kernels::launch_gr_pre_gated(d_xn_, d_gate_hc_, d_mixed_, H, hc, ps);
    }

    kernels::launch_gemv(w_output_.type, w_output_.ptr, d_mixed_, d_logits_, static_cast<int>(tok_.vocab_size()), H, ps);
    kernels::launch_argmax_f32(d_logits_, static_cast<int>(tok_.vocab_size()), dev0_ptr(s_next_tok_), ps);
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
    const int n_layers = static_cast<int>(layers_.size());
    pre_graphs_.assign(n_layers, nullptr);
    shared_graphs_.assign(n_layers, nullptr);

    for (int l = 0; l < n_layers; ++l) {
        hipGraph_t g = nullptr;
        if (hipStreamBeginCapture(ps, hipStreamCaptureModeRelaxed) != hipSuccess) { destroy_graphs(); return; }
        record_layer_pre(l, ps);
        if (hipStreamEndCapture(ps, &g) != hipSuccess || !g) { destroy_graphs(); return; }
        if (hipGraphInstantiate(&pre_graphs_[l], g, nullptr, nullptr, 0) != hipSuccess) {
            hipGraphDestroy(g);
            destroy_graphs();
            return;
        }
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
        hipGraphDestroy(sg);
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
    hipGraphDestroy(lg);
    graphs_ready_ = true;
}

void UkaEngine::reset_state() {
    hipSetDevice(rt_.primary().id);
    const auto& cfg = model_.config();
    const int n_layers = static_cast<int>(cfg.block_count);
    for (int l = 0; l < n_layers; ++l) {
        if (gdn_state_[l]) {
            hipMemset(gdn_state_[l], 0, size_t(cfg.ssm_state_size) * cfg.ssm_time_step_rank * cfg.ssm_state_size * sizeof(float));
            hipMemset(gdn_conv_state_[l], 0, size_t(10240) * (cfg.ssm_conv_kernel - 1) * sizeof(float));
        }
        if (k_cache_[l]) {
            const size_t bytes = size_t(cfg.head_count_kv) * max_seq_ * cfg.key_length * sizeof(__half);
            hipMemset(k_cache_[l], 0, bytes);
            hipMemset(v_cache_[l], 0, bytes);
        }
    }
    if (ple_hist_dev_) {
        hipMemset(ple_hist_dev_, 0, size_t(cfg.embedding_length) * cfg.hc_count * 9 * sizeof(float));
    }
    cur_pos_ = 0;
    ple_prev_[0] = -1;
    ple_prev_[1] = -1;
}

void UkaEngine::compute_ple_host(int32_t token_id, float* out_2560) {
    const auto& cfg = model_.config();
    constexpr int kNgram = 3;
    constexpr int kHeadsPerNgram = 8;
    constexpr int kHeadDim = 160;
    constexpr size_t kRowBytes = (kHeadDim / 32) * sizeof(BlockIQ4_NL); // 5 * 18 = 90 bytes
    const int32_t eos = static_cast<int32_t>(cfg.ple_eos_token_id);

    int64_t ctx[kNgram];
    ctx[0] = token_id;
    bool cut = false;
    for (int s = 1; s < kNgram; ++s) {
        int32_t t = cut ? -1 : ple_prev_[kNgram - 1 - s];
        cut = cut || (t < 0) || (t == eos);
        ctx[s] = cut ? eos : t;
    }

    int head_idx = 0;
    for (int n = 2; n <= kNgram; ++n) {
        uint64_t mixed = static_cast<uint64_t>(ctx[0]) * cfg.ple_layer_multipliers[0];
        for (int j = 1; j < n; ++j) {
            mixed ^= static_cast<uint64_t>(ctx[j]) * cfg.ple_layer_multipliers[j];
        }
        for (int g = 0; g < kHeadsPerNgram; ++g, ++head_idx) {
            const uint64_t row = (mixed % cfg.ple_head_vocab_sizes[head_idx]) + cfg.ple_head_offsets[head_idx];
            const uint8_t* src = ple_table_host_ + row * kRowBytes;
            float* dst = out_2560 + head_idx * kHeadDim;
            for (int b = 0; b < kHeadDim / 32; ++b) {
                const uint8_t* blk = src + b * 18;
                uint16_t dbits;
                std::memcpy(&dbits, blk, 2);
                const float d = f16_to_f32_host(dbits);
                const uint8_t* qs = blk + 2;
                for (int j = 0; j < 16; ++j) {
                    dst[b * 32 + j]      = d * float(kIQ4NLValues[qs[j] & 0x0F]);
                    dst[b * 32 + j + 16] = d * float(kIQ4NLValues[qs[j] >> 4]);
                }
            }
        }
    }

    // Advance 2-token history (oldest first)
    ple_prev_[0] = ple_prev_[1];
    ple_prev_[1] = token_id;
}

bool UkaEngine::forward_token(int32_t token_id, int32_t& next_token, std::string& err) {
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

    *s_pos_ = cur_pos_;

    // Precompute PLE embedding on CPU (takes ~5 us) and upload async
    compute_ple_host(token_id, s_ple_emb_host_);
    hipMemcpyAsync(d_ple_emb_, s_ple_emb_host_, H * sizeof(float), hipMemcpyHostToDevice, ps);

    // 1. Token embedding -> R[4, 2560]
    kernels::launch_embed_q8_0_to_hc(w_token_embd_.ptr, token_id, d_R_, H, hc, ps);

    const bool prof = (std::getenv("UKA_PROF") != nullptr);
    const bool use_graphs = graphs_ready_;
    auto now_ms = []() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double t_pre = 0, t_moe_wait = 0, t_lm = 0;
    int total_hot = 0, total_cold = 0;

    auto spin_wait = [](hipStream_t st, hipEvent_t ev) {
        hipEventRecord(ev, st);
        while (hipEventQuery(ev) == hipErrorNotReady) {
            _mm_pause();
        }
    };

    // 2. 48 Transformer blocks (36 GDN + 12 QSA, each with Hyper-Connections + Dual-GPU MoE)
    for (int l = 0; l < n_layers; ++l) {
        const auto& lw = layers_[l];
        double tp0 = prof ? now_ms() : 0.0;

        if (use_graphs) {
            hipGraphLaunch(pre_graphs_[l], ps);
        } else {
            record_layer_pre(l, ps);
        }
        spin_wait(ps, ev_primary_);
        double tp1 = prof ? now_ms() : 0.0;
        if (prof) t_pre += tp1 - tp0;

        // Partition Top-10 into Hot (R9700 VRAM) vs Cold (8060S UMA) using by-value kernarg structs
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
                cold_args.ids[k_cold] = eid;
                cold_args.w[k_cold]   = w;
                ++k_cold;
            }
        }

        // Launch 8060S Cold Experts FIRST (runs in parallel with R9700 hc_ffn_inject + Shared + Hot Experts!)
        if (k_cold > 0 && rt_.has_helper()) {
            hipSetDevice(rt_.helper().id);
            kernels::launch_fused_cold_moe_generic(
                lw.exp_gate_type, lw.cold_gate_base,
                lw.exp_up_type,   lw.cold_up_base,
                lw.exp_down_type, lw.cold_down_base,
                dev1_ptr(s_x_fp16_), cold_args, h8060_inter_, dev1_ptr(s_cold_out_),
                H, FFN, k_cold, hs);
            hipEventRecord(ev_helper_, hs);
            hipSetDevice(rt_.primary().id);
        }

        // Meanwhile on R9700: hc_ffn_inject + Shared Expert (1 HIP Graph launch!) + Hot Experts
        if (use_graphs) {
            hipGraphLaunch(shared_graphs_[l], ps);
        } else {
            record_layer_shared(l, ps);
        }

        if (k_hot > 0) {
            kernels::launch_fused_experts_r9700(
                lw.exp_gate_type, lw.exp_up_type, lw.exp_down_type,
                hot_args, d_x_fp16_, d_hot_inter_, d_hot_out_,
                H, FFN, k_hot, ps);
        }

        // Spin-wait for 8060S cold experts (returns only 5 KB FP16!) and combine
        if (k_cold > 0 && rt_.has_helper()) {
            while (hipEventQuery(ev_helper_) == hipErrorNotReady) {
                _mm_pause();
            }
        }
        total_hot += k_hot; total_cold += k_cold;
        kernels::launch_moe_combine_and_gr_write(d_sh_out_, d_hot_out_, dev0_ptr(s_cold_out_),
                                                 k_hot > 0, k_cold > 0, d_inject_, d_R_, H, hc, ps);
        if (prof) { spin_wait(ps, ev_primary_); t_moe_wait += now_ms() - tp1; }
    }

    double tp_lm0 = prof ? now_ms() : 0.0;
    // 3. Final HC collapse -> LM Head -> Argmax
    if (use_graphs) {
        hipGraphLaunch(lm_graph_, ps);
    } else {
        record_lm_head(ps);
    }
    spin_wait(ps, ev_primary_);
    if (prof && cur_pos_ == 25) {
        t_lm = now_ms() - tp_lm0;
        double sum = t_pre + t_moe_wait + t_lm;
        std::fprintf(stderr, "\n[uka-prof pos=%d] total=%.2fms | pre=%.2f | moe=%.2f (hot=%d cold=%d hit=%.1f%%) | lm=%.2f\n",
                     cur_pos_, sum, t_pre, t_moe_wait,
                     total_hot, total_cold, 100.0 * total_hot / std::max(1, total_hot + total_cold), t_lm);
        std::fflush(stderr);
    }

    next_token = *s_next_tok_;
    ++cur_pos_;
    return true;
}

} // namespace uka
