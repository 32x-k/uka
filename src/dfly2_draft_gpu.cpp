// DFly2 GPU student forward — checkpoint staging + per-block driver (P6).
// See include/uka/dfly2_gpu.hpp. The launch sequence mirrors
// dfly2_draft_forward in src/dfly2_draft.cpp op-for-op.

#include "uka/dfly2_gpu.hpp"
#include "uka/dfly2_export.hpp"   // dfly2_f16_to_f32

#include <algorithm>
#include <cstring>

namespace uka {

namespace {

// Decode a whole tensor to a host fp32 vector (same values f32_at yields).
bool tensor_to_f32(const Dfly2Tensor& t, std::vector<float>& out, std::string& err) {
    const int64_t n = t.numel();
    if (n <= 0 || !t.data) { err = "DFly2 GPU stage: empty tensor " + t.name; return false; }
    out.resize(size_t(n));
    switch (t.dtype) {
        case Dfly2DType::F32:
            std::memcpy(out.data(), t.data, size_t(n) * sizeof(float));
            return true;
        case Dfly2DType::F16: {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(t.data);
            for (int64_t i = 0; i < n; ++i) out[size_t(i)] = dfly2_f16_to_f32(p[i]);
            return true;
        }
        case Dfly2DType::BF16: {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(t.data);
            for (int64_t i = 0; i < n; ++i) {
                const uint32_t u = uint32_t(p[i]) << 16;
                std::memcpy(&out[size_t(i)], &u, 4);
            }
            return true;
        }
        default:
            err = "DFly2 GPU stage: unsupported dtype for " + t.name;
            return false;
    }
}

float* stage_f32(const Dfly2Tensor* t, Dfly2GpuState& st, std::string& err, bool& ok) {
    if (!t || !ok) return nullptr;
    std::vector<float> host;
    if (!tensor_to_f32(*t, host, err)) { ok = false; return nullptr; }
    float* d = nullptr;
    if (hipMalloc(&d, host.size() * sizeof(float)) != hipSuccess ||
        hipMemcpy(d, host.data(), host.size() * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
        err = "DFly2 GPU stage: upload failed for " + t->name;
        ok = false;
        return nullptr;
    }
    st.allocs.push_back(d);
    return d;
}

float* alloc_f32(int64_t n, Dfly2GpuState& st, std::string& err, bool& ok) {
    if (!ok) return nullptr;
    float* d = nullptr;
    if (hipMalloc(&d, size_t(n) * sizeof(float)) != hipSuccess) {
        err = "DFly2 GPU stage: scratch alloc failed";
        ok = false;
        return nullptr;
    }
    st.allocs.push_back(d);
    return d;
}

void* alloc_bytes(size_t bytes, Dfly2GpuState& st, std::string& err, bool& ok) {
    if (!ok) return nullptr;
    void* d = nullptr;
    if (hipMalloc(&d, bytes) != hipSuccess) {
        err = "DFly2 GPU stage: scratch alloc failed";
        ok = false;
        return nullptr;
    }
    st.misc.push_back(d);
    return d;
}

} // namespace

bool dfly2_gpu_stage(const Dfly2Checkpoint& ck, Dfly2GpuState& st, std::string& err) {
    if (!ck.loaded) { err = "DFly2 GPU stage: checkpoint not loaded"; return false; }
    const Dfly2Config& c = ck.cfg;
    const int64_t H = c.hidden_size, I = c.inter_size, hd = c.head_dim;
    const int B = c.block_size, V = c.vocab_size;
    const int n_q = c.n_q_heads, n_kv = c.n_kv_heads;
    if (c.n_layers <= 0 || c.n_layers > 8) { err = "DFly2 GPU stage: bad n_layers"; return false; }
    bool ok = true;

    st.w.n_layers   = c.n_layers;
    st.w.token_embd = stage_f32(ck.token_embd, st, err, ok);
    st.w.lm_head    = stage_f32(ck.lm_head, st, err, ok);
    st.w.final_norm = stage_f32(ck.final_norm, st, err, ok);
    for (int i = 0; i < c.n_layers; ++i) {
        const Dfly2LayerRef& lw = ck.layers[size_t(i)];
        kernels::Dfly2DevLayer& d = st.w.layers[i];
        d.input_norm     = stage_f32(lw.input_norm, st, err, ok);
        d.post_attn_norm = stage_f32(lw.post_attn_norm, st, err, ok);
        d.q_norm         = stage_f32(lw.q_norm, st, err, ok);
        d.k_norm         = stage_f32(lw.k_norm, st, err, ok);
        d.q_proj         = stage_f32(lw.q_proj, st, err, ok);
        d.k_proj         = stage_f32(lw.k_proj, st, err, ok);
        d.v_proj         = stage_f32(lw.v_proj, st, err, ok);
        d.o_proj         = stage_f32(lw.o_proj, st, err, ok);
        d.gate_proj      = stage_f32(lw.gate_proj, st, err, ok);
        d.up_proj        = stage_f32(lw.up_proj, st, err, ok);
        d.down_proj      = stage_f32(lw.down_proj, st, err, ok);
    }
    if (c.has_tap_fusion) {
        st.w.fc          = stage_f32(ck.fc, st, err, ok);
        st.w.hidden_norm = stage_f32(ck.hidden_norm, st, err, ok);
    }
    if (c.has_mtp_fusion) {
        st.w.eh_proj   = stage_f32(ck.eh_proj, st, err, ok);
        st.w.eh_e_norm = stage_f32(ck.eh_e_norm, st, err, ok);
        st.w.eh_h_norm = stage_f32(ck.eh_h_norm, st, err, ok);
    }
    if (c.has_hidden_correction) {
        st.w.corr_gate   = stage_f32(ck.corr_gate, st, err, ok);
        st.w.corr_up     = stage_f32(ck.corr_up, st, err, ok);
        st.w.corr_down   = stage_f32(ck.corr_down, st, err, ok);
        st.w.corr_h_norm = stage_f32(ck.corr_h_norm, st, err, ok);
        st.w.corr_e_norm = stage_f32(ck.corr_e_norm, st, err, ok);
    }

    const int64_t qo = int64_t(n_q) * 2 * hd, qi = int64_t(n_q) * hd, ko = int64_t(n_kv) * hd;
    kernels::Dfly2DevScratch& s = st.s;
    s.h       = alloc_f32(int64_t(B) * H, st, err, ok);
    s.xn      = alloc_f32(H, st, err, ok);
    s.cat     = alloc_f32(2 * H, st, err, ok);
    s.tmp     = alloc_f32(std::max<int64_t>({qo, qi, ko, H}), st, err, ok);
    s.qf      = alloc_f32(int64_t(B) * qo, st, err, ok);
    s.kr      = alloc_f32(int64_t(B) * ko, st, err, ok);
    s.vr      = alloc_f32(int64_t(B) * ko, st, err, ok);
    s.attn    = alloc_f32(int64_t(B) * qi, st, err, ok);
    s.mlp_a   = alloc_f32(I, st, err, ok);
    s.mlp_b   = alloc_f32(I, st, err, ok);
    s.hn      = alloc_f32(int64_t(B) * H, st, err, ok);
    s.e_prev  = alloc_f32(H, st, err, ok);
    s.logits  = alloc_f32(int64_t(B - 1) * V, st, err, ok);
    s.out_prob= alloc_f32(B, st, err, ok);
    s.q_gated = static_cast<__half*>(alloc_bytes(size_t(B) * size_t(qo) * sizeof(__half), st, err, ok));
    s.blk_k   = static_cast<__half*>(alloc_bytes(size_t(B) * size_t(ko) * sizeof(__half), st, err, ok));
    s.blk_v   = static_cast<__half*>(alloc_bytes(size_t(B) * size_t(ko) * sizeof(__half), st, err, ok));
    s.row_tok = static_cast<int32_t*>(alloc_bytes(size_t(B) * sizeof(int32_t), st, err, ok));
    s.pos_dev = static_cast<int32_t*>(alloc_bytes(size_t(B) * sizeof(int32_t), st, err, ok));
    s.out_tok = static_cast<int32_t*>(alloc_bytes(size_t(B) * sizeof(int32_t), st, err, ok));

    // Expanded ctx positions: sparse tiles + local window + block guard.
    st.pos_cap_ = (c.max_sparse_tiles + c.local_tiles) * c.tile_size + 64;
    for (int i = 0; i < 8; ++i)
        st.d_pos_[i] = static_cast<int32_t*>(alloc_bytes(size_t(st.pos_cap_) * sizeof(int32_t), st, err, ok));

    if (!ok) { dfly2_gpu_release(st); return false; }
    st.staged = true;
    return true;
}

void dfly2_gpu_release(Dfly2GpuState& st) {
    for (float* p : st.allocs) if (p) hipFree(p);
    for (void* p : st.misc)    if (p) hipFree(p);
    if (st.staged_kv) hipFree(st.staged_kv);
    st.allocs.clear();
    st.misc.clear();
    st = Dfly2GpuState{};
}

bool dfly2_gpu_forward(Dfly2GpuState& st, const Dfly2Config& cfg,
                       const Dfly2GpuPairCtx* ctx, int n_pairs,
                       int32_t anchor_tok, int anchor_pos,
                       const float* anchor_hidden_dev, const float* taps_dev,
                       std::vector<int32_t>& out_tokens,
                       std::vector<float>& out_probs,
                       std::string& err, hipStream_t ps, std::vector<float>* out_logits) {
    if (!st.staged) { err = "DFly2 GPU forward: not staged"; return false; }
    if (!ctx || n_pairs < cfg.n_paired_layers) { err = "DFly2 GPU forward: bad ctx"; return false; }
    kernels::Dfly2DevCtx dctx[8];
    for (int i = 0; i < n_pairs; ++i) {
        dctx[i].k = ctx[i].k;
        dctx[i].v = ctx[i].v;
        dctx[i].head_stride = ctx[i].head_stride;
        dctx[i].seq_stride  = ctx[i].seq_stride;
        dctx[i].len = ctx[i].len;
        dctx[i].pos = ctx[i].pos;
        dctx[i].n_pos = ctx[i].n_pos;
    }
    kernels::Dfly2FwdGeom g{};
    g.hidden = cfg.hidden_size;
    g.inter = cfg.inter_size;
    g.head_dim = cfg.head_dim;
    g.n_q = cfg.n_q_heads;
    g.n_kv = cfg.n_kv_heads;
    g.block_rows = cfg.block_size;
    g.vocab = cfg.vocab_size;
    g.rope_dim = cfg.rope_dim;
    g.rope_theta = cfg.rope_theta;
    g.rms_eps = cfg.rms_eps;
    g.mask_token_id = cfg.mask_token_id;
    g.causal_block = cfg.causal_block_mask ? 1 : 0;
    g.has_tap_fusion = cfg.has_tap_fusion ? 1 : 0;
    g.has_mtp_fusion = cfg.has_mtp_fusion ? 1 : 0;
    g.has_hidden_correction = cfg.has_hidden_correction ? 1 : 0;

    if (!kernels::launch_dfly2_student_forward(st.w, dctx, n_pairs, g,
                                               anchor_tok, anchor_pos,
                                               anchor_hidden_dev, taps_dev,
                                               st.s, ps)) {
        err = "DFly2 GPU forward: launch failed";
        return false;
    }
    const int ns = g.block_rows - 1;
    out_tokens.resize(size_t(ns));
    out_probs.resize(size_t(ns));
    if (out_logits) {
        out_logits->resize(size_t(ns) * g.vocab);
        if (hipMemcpyAsync(out_logits->data(), st.s.logits, out_logits->size() * sizeof(float), hipMemcpyDeviceToHost, ps) != hipSuccess) {
            err = "DFly2 GPU forward: logits D2H failed"; return false;
        }
    }
    if (hipMemcpyAsync(out_tokens.data(), st.s.out_tok, size_t(ns) * sizeof(int32_t), hipMemcpyDeviceToHost, ps) != hipSuccess ||
        hipMemcpyAsync(out_probs.data(), st.s.out_prob, size_t(ns) * sizeof(float), hipMemcpyDeviceToHost, ps) != hipSuccess ||
        hipStreamSynchronize(ps) != hipSuccess) {
        err = "DFly2 GPU forward: result D2H failed";
        return false;
    }
    return true;
}

bool dfly2_gpu_stage_kv(Dfly2GpuState& st, const uint16_t* host, size_t elements,
                        std::string& err) {
    if (!host || !elements) { err = "DFly2 GPU KV staging: empty input"; return false; }
    if (elements > st.staged_kv_capacity) {
        if (st.staged_kv) hipFree(st.staged_kv);
        st.staged_kv = nullptr;
        st.staged_kv_capacity = 0;
        if (hipMalloc(&st.staged_kv, elements * sizeof(uint16_t)) != hipSuccess) {
            err = "DFly2 GPU KV staging: allocation failed"; return false;
        }
        st.staged_kv_capacity = elements;
    }
    if (hipMemcpy(st.staged_kv, host, elements * sizeof(uint16_t), hipMemcpyHostToDevice) != hipSuccess) {
        err = "DFly2 GPU KV staging: upload failed"; return false;
    }
    return true;
}

} // namespace uka
