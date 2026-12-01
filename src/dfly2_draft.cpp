// DFly2 block-parallel draft forward — host reference implementation (P5).
// See include/uka/dfly2_draft.hpp for the contract and
// scripts/dfly2_student_proto.py for the P0 semantics this mirrors.

#include "uka/dfly2_draft.hpp"
#include "uka/dfly2_export.hpp"   // dfly2_f16_to_f32

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace uka {

namespace {

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// y = w[r,:] . x  (w is [N,K] row-major); dtype-specialized inner loop.
float dot_row(const Dfly2Tensor& w, int64_t r, const float* x, int64_t K) {
    const size_t esz = dfly2_dtype_size(w.dtype);
    const uint8_t* base = w.data + size_t(r) * size_t(K) * esz;
    float acc = 0.0f;
    switch (w.dtype) {
        case Dfly2DType::F16: {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(base);
            for (int64_t k = 0; k < K; ++k) acc += dfly2_f16_to_f32(p[k]) * x[k];
            return acc;
        }
        case Dfly2DType::BF16: {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(base);
            for (int64_t k = 0; k < K; ++k) acc += bf16_to_f32(p[k]) * x[k];
            return acc;
        }
        case Dfly2DType::F32: {
            const float* p = reinterpret_cast<const float*>(base);
            for (int64_t k = 0; k < K; ++k) acc += p[k] * x[k];
            return acc;
        }
        default:
            return 0.0f;
    }
}

// y[N] = W[N,K] * x[K]
void matvec(const Dfly2Tensor& w, const float* x, float* y, int64_t N, int64_t K) {
    for (int64_t n = 0; n < N; ++n) y[n] = dot_row(w, n, x, K);
}

// Decode row `r` of a [N,K] tensor into f32 dst[0..K).
void row_to_f32(const Dfly2Tensor& w, int64_t r, float* dst, int64_t K) {
    const size_t esz = dfly2_dtype_size(w.dtype);
    const uint8_t* base = w.data + size_t(r) * size_t(K) * esz;
    switch (w.dtype) {
        case Dfly2DType::F16: {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(base);
            for (int64_t k = 0; k < K; ++k) dst[k] = dfly2_f16_to_f32(p[k]);
            return;
        }
        case Dfly2DType::BF16: {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(base);
            for (int64_t k = 0; k < K; ++k) dst[k] = bf16_to_f32(p[k]);
            return;
        }
        case Dfly2DType::F32: {
            std::memcpy(dst, base, size_t(K) * sizeof(float));
            return;
        }
        default:
            for (int64_t k = 0; k < K; ++k) dst[k] = w.f32_at(size_t(r) * size_t(K) + k);
            return;
    }
}

// gamma[n] element fetch for a norm weight (F16/BF16/F32 allowed).
void gamma_to_f32(const Dfly2Tensor& g, float* dst, int64_t n) {
    row_to_f32(g, 0, dst, n);
}

// y = (x / rms(x)) * gamma, eps inside the rsqrt like the kernels/proto.
void rms_norm(const float* x, const float* gamma, float* y, int64_t n, float eps) {
    float ss = 0.0f;
    for (int64_t i = 0; i < n; ++i) ss += x[i] * x[i];
    const float inv = 1.0f / std::sqrt(ss / float(n) + eps);
    for (int64_t i = 0; i < n; ++i) y[i] = x[i] * inv * gamma[i];
}

// In-place NeoX partial RoPE on the first n_rot dims, pairs (i, i + n_rot/2)
// — identical to rms_norm_and_neox_rope_row / partial_neox_rope.
void rope_partial(float* v, int n_rot, int pos, float theta) {
    const int half = n_rot >> 1;
    for (int i = 0; i < half; ++i) {
        const float inv_freq = std::pow(theta, -2.0f * float(i) / float(n_rot));
        const float ang = float(pos) * inv_freq;
        const float s = std::sin(ang), c = std::cos(ang);
        const float x0 = v[i], x1 = v[i + half];
        v[i]        = x0 * c - x1 * s;
        v[i + half] = x0 * s + x1 * c;
    }
}

inline float silu_f(float x) { return x / (1.0f + std::exp(-x)); }

} // namespace

bool dfly2_draft_forward(const Dfly2Checkpoint& ckpt,
                         const Dfly2DraftContext& ctx,
                         const Dfly2DraftInput& in,
                         Dfly2DraftOutput& out,
                         std::string& err,
                         bool keep_logits) {
    out = Dfly2DraftOutput{};
    if (!ckpt.loaded) { err = "DFly2 draft: checkpoint not loaded"; return false; }
    const Dfly2Config& c = ckpt.cfg;
    const int64_t H  = c.hidden_size;
    const int64_t I  = c.inter_size;
    const int64_t hd = c.head_dim;
    const int n_q  = c.n_q_heads;
    const int n_kv = c.n_kv_heads;
    const int64_t qi = c.attn_in_dim();
    const int64_t qo = c.q_out_dim();
    const int64_t ko = c.kv_out_dim();
    const int V = c.vocab_size;
    const int B = c.block_size;

    if (B < 2 || B > c.max_block_rows) {
        err = "DFly2 draft: block_size out of range";
        return false;
    }
    if (in.anchor_token < 0 || in.anchor_token >= V ||
        int64_t(c.mask_token_id) >= V) {
        err = "DFly2 draft: anchor/mask token id out of vocab";
        return false;
    }
    if (in.anchor_pos < 0) { err = "DFly2 draft: negative anchor_pos"; return false; }
    if (ctx.n_pairs < c.n_paired_layers || !ctx.kv || !ctx.index) {
        err = "DFly2 draft: missing paired-layer context views";
        return false;
    }

    // ---- Scratch -----------------------------------------------------------
    std::vector<float> h(size_t(B) * H), xn(H), tmp(std::max<int64_t>({qo, qi, ko, H}));
    std::vector<float> q_gated(size_t(B) * n_q * 2 * hd);
    std::vector<float> blk_k(size_t(B) * n_kv * hd);
    std::vector<float> blk_v(size_t(B) * n_kv * hd);
    std::vector<float> attn(size_t(B) * qi);
    std::vector<float> g_in(H), g_out(std::max(I, H)), g_up(std::max(I, H));
    std::vector<float> g_in_norm(H), hnorm(H);
    std::vector<float> e_prev(H);
    std::vector<float> lm_row(H);
    std::vector<float> norms_scratch(std::max<int64_t>(H, hd));   // decoded norm gammas
    std::vector<float> g_attn_norm(hd), g_mlp_norm(H), g_final(H), g_hid(H);
    gamma_to_f32(*ckpt.final_norm, g_final.data(), H);

    // ---- Block input: h[r] = E(row r token) --------------------------------
    for (int r = 0; r < B; ++r) {
        const int64_t tok = (r == 0) ? int64_t(in.anchor_token) : int64_t(c.mask_token_id);
        row_to_f32(*ckpt.token_embd, tok, h.data() + size_t(r) * H, H);
    }

    // ---- Tap fusion: h += hidden_norm(fc(taps)) (zeros -> exact no-op) -----
    if (c.has_tap_fusion) {
        std::vector<float> zeros(5 * H, 0.0f);
        const float* taps = in.taps ? in.taps : zeros.data();
        matvec(*ckpt.fc, taps, tmp.data(), H, 5 * H);
        gamma_to_f32(*ckpt.hidden_norm, norms_scratch.data(), H);
        rms_norm(tmp.data(), norms_scratch.data(), g_in.data(), H, c.rms_eps);
        for (int r = 0; r < B; ++r)
            for (int64_t d = 0; d < H; ++d) h[size_t(r) * H + d] += g_in[size_t(d)];
    }

    // ---- MTP slot0 fusion on the anchor row --------------------------------
    if (c.has_mtp_fusion && in.anchor_hidden) {
        gamma_to_f32(*ckpt.eh_e_norm, norms_scratch.data(), H);
        rms_norm(h.data(), norms_scratch.data(), g_in.data(), H, c.rms_eps);
        gamma_to_f32(*ckpt.eh_h_norm, norms_scratch.data(), H);
        rms_norm(in.anchor_hidden, norms_scratch.data(), hnorm.data(), H, c.rms_eps);
        std::vector<float> cat(2 * H);
        std::memcpy(cat.data(), g_in.data(), size_t(H) * sizeof(float));
        std::memcpy(cat.data() + H, hnorm.data(), size_t(H) * sizeof(float));
        matvec(*ckpt.eh_proj, cat.data(), tmp.data(), H, 2 * H);
        for (int64_t d = 0; d < H; ++d) h[d] += tmp[size_t(d)];
    }

    // ---- Student layers -----------------------------------------------------
    const int64_t qi_hd = qi;                     // n_q * hd
    for (int li = 0; li < c.n_layers; ++li) {
        const Dfly2LayerRef& lw = ckpt.layers[size_t(li)];
        gamma_to_f32(*lw.input_norm, norms_scratch.data(), H);
        gamma_to_f32(*lw.q_norm, g_attn_norm.data(), hd);
        const int ctx_pair = (li < c.n_paired_layers) ? li : c.n_paired_layers - 1;

        // Q / K / V projections for every block row.
        for (int r = 0; r < B; ++r) {
            rms_norm(h.data() + size_t(r) * H, norms_scratch.data(), xn.data(), H, c.rms_eps);
            matvec(*lw.q_proj, xn.data(), tmp.data(), qo, H);
            std::memcpy(q_gated.data() + size_t(r) * n_q * 2 * hd, tmp.data(),
                        size_t(qo) * sizeof(float));
            matvec(*lw.k_proj, xn.data(), tmp.data(), ko, H);
            std::memcpy(blk_k.data() + size_t(r) * n_kv * hd, tmp.data(),
                        size_t(ko) * sizeof(float));
            matvec(*lw.v_proj, xn.data(), tmp.data(), ko, H);
            std::memcpy(blk_v.data() + size_t(r) * n_kv * hd, tmp.data(),
                        size_t(ko) * sizeof(float));
        }
        // Per-head QK norm + NeoX partial RoPE (block rows only — context is
        // already normalized/roped inside the target's committed cache).
        gamma_to_f32(*lw.k_norm, g_mlp_norm.data(), hd);   // reuse scratch for k_norm
        for (int r = 0; r < B; ++r) {
            const int pos = in.anchor_pos + r;
            for (int hh = 0; hh < n_q; ++hh) {
                float* q = q_gated.data() + (size_t(r) * n_q + hh) * 2 * hd;
                rms_norm(q, g_attn_norm.data(), lm_row.data(), hd, c.rms_eps);
                std::memcpy(q, lm_row.data(), size_t(hd) * sizeof(float));
                rope_partial(q, c.rope_dim, pos, c.rope_theta);
            }
            for (int hh = 0; hh < n_kv; ++hh) {
                float* k = blk_k.data() + (size_t(r) * n_kv + hh) * hd;
                rms_norm(k, g_mlp_norm.data(), lm_row.data(), hd, c.rms_eps);
                std::memcpy(k, lm_row.data(), size_t(hd) * sizeof(float));
                rope_partial(k, c.rope_dim, pos, c.rope_theta);
            }
        }

        // Sparse block attention over the paired target layer's committed KV.
        Dfly2SparseIndex sel = ctx.index[ctx_pair];
        sel.anchor_pos = std::min(sel.anchor_pos, in.anchor_pos);
        if (!dfly2_qsa_attention_ref(q_gated.data(), blk_k.data(), blk_v.data(),
                                     B, n_q, n_kv, int(hd), ctx.kv[ctx_pair], sel,
                                     c.causal_block_mask, attn.data())) {
            err = "DFly2 draft: attention failed on layer " + std::to_string(li);
            return false;
        }

        gamma_to_f32(*lw.post_attn_norm, g_mlp_norm.data(), H);
        for (int r = 0; r < B; ++r) {
            // Residual: h += o_proj(attn_out)
            matvec(*lw.o_proj, attn.data() + size_t(r) * qi_hd, tmp.data(), H, qi_hd);
            float* hr = h.data() + size_t(r) * H;
            for (int64_t d = 0; d < H; ++d) hr[d] += tmp[size_t(d)];
            // MLP: h += down(silu(gate(xn)) * up(xn))
            rms_norm(hr, g_mlp_norm.data(), xn.data(), H, c.rms_eps);
            matvec(*lw.gate_proj, xn.data(), g_out.data(), I, H);
            matvec(*lw.up_proj,   xn.data(), g_up.data(),  I, H);
            for (int64_t d = 0; d < I; ++d) g_up[size_t(d)] = silu_f(g_out[size_t(d)]) * g_up[size_t(d)];
            matvec(*lw.down_proj, g_up.data(), tmp.data(), H, I);
            for (int64_t d = 0; d < H; ++d) hr[d] += tmp[size_t(d)];
        }
    }

    // ---- Final norm + optional hidden correction ---------------------------
    std::vector<float> hn(size_t(B) * H);
    for (int r = 0; r < B; ++r)
        rms_norm(h.data() + size_t(r) * H, g_final.data(), hn.data() + size_t(r) * H, H, c.rms_eps);
    if (c.has_hidden_correction) {
        gamma_to_f32(*ckpt.corr_h_norm, g_in_norm.data(), H);
        gamma_to_f32(*ckpt.corr_e_norm, g_mlp_norm.data(), H);
        std::vector<float> cat(2 * H), en(H);
        for (int r = 0; r < B; ++r) {
            // e_prev[r] = E(block_token[r-1]), zeros at r=0 (proto: label-free
            // previous *input* embedding — never a future ground-truth token).
            if (r == 0) {
                std::fill(en.begin(), en.end(), 0.0f);
            } else {
                const int64_t tok = (r == 1) ? int64_t(in.anchor_token)
                                             : int64_t(c.mask_token_id);
                row_to_f32(*ckpt.token_embd, tok, e_prev.data(), H);
                std::memcpy(en.data(), e_prev.data(), size_t(H) * sizeof(float));
            }
            rms_norm(hn.data() + size_t(r) * H, g_in_norm.data(), cat.data(), H, c.rms_eps);
            rms_norm(en.data(), g_mlp_norm.data(), cat.data() + H, H, c.rms_eps);
            matvec(*ckpt.corr_gate, cat.data(), g_out.data(), H, 2 * H);
            matvec(*ckpt.corr_up,   cat.data(), g_up.data(),  H, 2 * H);
            for (int64_t d = 0; d < H; ++d) g_up[size_t(d)] = silu_f(g_out[size_t(d)]) * g_up[size_t(d)];
            matvec(*ckpt.corr_down, g_up.data(), tmp.data(), H, H);
            float* hr = hn.data() + size_t(r) * H;
            for (int64_t d = 0; d < H; ++d) hr[d] += tmp[size_t(d)];
        }
    }

    // ---- LM head on candidate slots 1..B-1 ----------------------------------
    out.n_slots = B - 1;
    out.tokens.resize(size_t(B - 1));
    out.top1_prob.resize(size_t(B - 1));
    if (keep_logits) out.logits.resize(size_t(B - 1) * V);
    std::vector<float> lg(V);
    for (int r = 1; r < B; ++r) {
        const int slot = r - 1;
        float* dst = keep_logits ? out.logits.data() + size_t(slot) * V : lg.data();
        matvec(*ckpt.lm_head, hn.data() + size_t(r) * H, dst, V, H);
        int argmax = 0;
        for (int v = 1; v < V; ++v) if (dst[v] > dst[argmax]) argmax = v;
        float denom = 0.0f;
        for (int v = 0; v < V; ++v) denom += std::exp(dst[v] - dst[argmax]);
        out.tokens[size_t(slot)]    = argmax;
        out.top1_prob[size_t(slot)] = 1.0f / denom;
    }
    return true;
}

} // namespace uka
