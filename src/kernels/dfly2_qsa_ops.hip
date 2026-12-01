// DFly2 drafter QSA12 kernels (P6) — see include/uka/dfly2_kernels.hpp.
// Device twins of the host reference (dfly2_qsa_attention_ref in
// src/dfly2_loader.cpp); verified against it by uka-dfly2-forward-test's
// CPU oracle. GPU execution is NOT yet exercised end-to-end.

#include "uka/dfly2_kernels.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cmath>

namespace uka::kernels {

namespace {

__device__ __forceinline__ float dfly2_wave32_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor(v, mask, 32);
    return v;
}

__device__ __forceinline__ float dfly2_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// RMSNorm one head row (hd <= 256, 32 lanes x <=8 elems) + NeoX partial RoPE
// into shared scratch, then out as fp16. Shared layout: s_row[hd] f32.
__device__ __forceinline__ void dfly2_norm_rope_head(
    const float* __restrict__ in_row,
    const float* __restrict__ gamma,
    float* __restrict__ s_row,
    __half* __restrict__ out_fp16,
    int hd, int n_rot, int pos, float freq_base, float eps, int lane) {
    float vals[8];
    const int vec = hd >> 5;
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 32 + lane;
        vals[i] = (i < vec && c < hd) ? in_row[c] : 0.0f;
        sq = fmaf(vals[i], vals[i], sq);
    }
    sq = dfly2_wave32_sum(sq);
    const float inv = rsqrtf(sq / float(hd) + eps);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 32 + lane;
        if (i < vec && c < hd) s_row[c] = vals[i] * inv * gamma[c];
    }
    __syncwarp();
    const int half = n_rot >> 1;
    if (lane < half) {
        const float inv_freq = powf(freq_base, -2.0f * float(lane) / float(n_rot));
        const float ang = float(pos) * inv_freq;
        float s, c;
        sincosf(ang, &s, &c);
        const float x0 = s_row[lane], x1 = s_row[lane + half];
        s_row[lane]        = x0 * c - x1 * s;
        s_row[lane + half] = x0 * s + x1 * c;
    }
    __syncwarp();
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 32 + lane;
        if (i < vec && c < hd) out_fp16[c] = __float2half(s_row[c]);
    }
}

// One wave32 block per (row, head): heads [0, n_q) -> Q (norm+rope) + gate
// copy; heads [n_q, n_q+n_kv) -> K (norm+rope) + V copy.
__global__ void dfly2_qkv_prepare_kernel(
    const float* __restrict__ q_full,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    __half* __restrict__ q_gated,
    __half* __restrict__ blk_k,
    __half* __restrict__ blk_v,
    const int32_t* __restrict__ pos,
    int n_q, int n_kv, int hd, int n_rot,
    float freq_base, float eps) {
    __shared__ float s_row[256];
    const int r    = blockIdx.x;
    const int h    = blockIdx.y;
    const int lane = threadIdx.x;
    const int p    = pos[r];
    if (h < n_q) {
        const float* in = q_full + (size_t(r) * n_q + h) * (2 * hd);
        __half* out = q_gated + (size_t(r) * n_q + h) * (2 * hd);
        dfly2_norm_rope_head(in, q_norm, s_row, out, hd, n_rot, p, freq_base, eps, lane);
        const int vec = hd >> 5;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int c = i * 32 + lane;
            if (i < vec && c < hd) out[hd + c] = __float2half(in[hd + c]);  // raw gate
        }
    } else {
        const int kvh = h - n_q;
        const float* kin = k_raw + (size_t(r) * n_kv + kvh) * hd;
        const float* vin = v_raw + (size_t(r) * n_kv + kvh) * hd;
        __half* kout = blk_k + (size_t(r) * n_kv + kvh) * hd;
        __half* vout = blk_v + (size_t(r) * n_kv + kvh) * hd;
        dfly2_norm_rope_head(kin, k_norm, s_row, kout, hd, n_rot, p, freq_base, eps, lane);
        const int vec = hd >> 5;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int c = i * 32 + lane;
            if (i < vec && c < hd) vout[c] = __float2half(vin[c]);
        }
    }
}

// One wave32 block per (row, q_head): online softmax over the expanded
// context list then visible block rows — same two-segment order as
// dfly2_qsa_attention_ref (single-pass online == two-pass result).
__global__ void dfly2_qsa_attn_kernel(
    const __half* __restrict__ q_gated,
    const __half* __restrict__ blk_k,
    const __half* __restrict__ blk_v,
    const __half* __restrict__ ctx_k,
    const __half* __restrict__ ctx_v,
    const int32_t* __restrict__ ctx_pos,
    int n_ctx, int ctx_len,
    float* __restrict__ out,
    int B, int n_q, int n_kv, int hd,
    int64_t ctx_head_stride, int64_t ctx_seq_stride,
    int causal_block) {
    const int row  = blockIdx.x / n_q;
    const int qh   = blockIdx.x % n_q;
    const int kvh  = qh / (n_q / n_kv);
    const int lane = threadIdx.x;
    const int vec  = hd >> 5;
    const int vec_off = lane * vec;
    const float scale = 1.0f / sqrtf(float(hd));

    const __half* qg = q_gated + (size_t(row) * n_q + qh) * (2 * hd);
    float q[8], g[8], o[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = vec_off + i;
        q[i] = (i < vec && c < hd) ? __half2float(qg[c]) * scale : 0.0f;
        g[i] = (i < vec && c < hd) ? __half2float(qg[hd + c]) : 0.0f;
        o[i] = 0.0f;
    }

    float m = -1e30f;
    float l = 0.0f;
    auto attend = [&](const __half* kp, const __half* vp) {
        float qk = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            if (i < vec) qk = fmaf(q[i], __half2float(kp[vec_off + i]), qk);
        qk = dfly2_wave32_sum(qk);
        const float mn    = fmaxf(m, qk);
        const float alpha = expf(m - mn);
        const float p     = expf(qk - mn);
        l = l * alpha + p;
        m = mn;
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            if (i < vec) o[i] = fmaf(p, __half2float(vp[vec_off + i]), o[i] * alpha);
    };

    for (int i = 0; i < n_ctx; ++i) {
        const int32_t pos = ctx_pos[i];
        if (pos < 0 || pos >= ctx_len) continue;
        attend(ctx_k + int64_t(kvh) * ctx_head_stride + int64_t(pos) * ctx_seq_stride,
               ctx_v + int64_t(kvh) * ctx_head_stride + int64_t(pos) * ctx_seq_stride);
    }
    const int blk_hi = causal_block ? row : B - 1;
    for (int j = 0; j <= blk_hi; ++j) {
        attend(blk_k + (size_t(j) * n_kv + kvh) * hd,
               blk_v + (size_t(j) * n_kv + kvh) * hd);
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* op = out + (size_t(row) * n_q + qh) * hd + vec_off;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        if (i < vec && vec_off + i < hd) op[i] = o[i] * inv_l * dfly2_sigmoid(g[i]);
}

// ---------------------------------------------------------------------------
// Full-forward primitives — fp32 device twins of the host reference ops in
// src/dfly2_draft.cpp (same accumulation structure, block-per-row GEMVs).
// ---------------------------------------------------------------------------

// One block (128 lanes) per output row: y[n] = W[n,:] . x.
__global__ void dfly2_gemv_kernel(const float* __restrict__ w,
                                  const float* __restrict__ x,
                                  float* __restrict__ y, int64_t K) {
    __shared__ float sred[128];
    const int64_t n = blockIdx.x;
    const float* wr = w + n * K;
    float acc = 0.0f;
    for (int64_t k = threadIdx.x; k < K; k += blockDim.x) acc = fmaf(wr[k], x[k], acc);
    sred[threadIdx.x] = acc;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (int(threadIdx.x) < s) sred[threadIdx.x] += sred[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) y[n] = sred[0];
}

// y = x ./ rms(x) * gamma — one 256-lane block, x read twice.
__global__ void dfly2_rmsnorm_kernel(const float* __restrict__ x,
                                     const float* __restrict__ gamma,
                                     float* __restrict__ y, int n, float eps) {
    __shared__ float sred[256];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss = fmaf(x[i], x[i], ss);
    sred[threadIdx.x] = ss;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (int(threadIdx.x) < s) sred[threadIdx.x] += sred[threadIdx.x + s];
        __syncthreads();
    }
    const float inv = rsqrtf(sred[0] / float(n) + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[i] = x[i] * inv * gamma[i];
}

__global__ void dfly2_axpy_kernel(float* __restrict__ y,
                                  const float* __restrict__ x, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) y[i] += x[i];
}

// h[r,:] += v[:] for all rows (tap fusion broadcast).
__global__ void dfly2_add_bcast_kernel(float* __restrict__ h,
                                       const float* __restrict__ v, int64_t cols) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (i < cols) h[int64_t(r) * cols + i] += v[i];
}

__global__ void dfly2_embed_rows_kernel(const float* __restrict__ emb,
                                        const int32_t* __restrict__ toks,
                                        float* __restrict__ h, int64_t cols) {
    const int r = blockIdx.x;
    const float* src = emb + int64_t(toks[r]) * cols;
    float* dst = h + int64_t(r) * cols;
    for (int64_t i = threadIdx.x; i < cols; i += blockDim.x) dst[i] = src[i];
}

__global__ void dfly2_swiglu_kernel(const float* __restrict__ g,
                                    float* __restrict__ u, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) u[i] *= g[i] / (1.0f + expf(-g[i]));
}

// One block per row: argmax + softmax mass at the argmax.
__global__ void dfly2_argmax_prob_kernel(const float* __restrict__ logits,
                                         int64_t vocab,
                                         int32_t* __restrict__ toks,
                                         float* __restrict__ probs) {
    __shared__ float smax[256];
    __shared__ int   sidx[256];
    __shared__ float ssum[256];
    const float* row = logits + int64_t(blockIdx.x) * vocab;
    float mx = -1e30f;
    int   mi = 0;
    for (int64_t i = threadIdx.x; i < vocab; i += blockDim.x) {
        const float v = row[i];
        if (v > mx) { mx = v; mi = int(i); }
    }
    smax[threadIdx.x] = mx;
    sidx[threadIdx.x] = mi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (int(threadIdx.x) < s && smax[threadIdx.x + s] > smax[threadIdx.x]) {
            smax[threadIdx.x] = smax[threadIdx.x + s];
            sidx[threadIdx.x] = sidx[threadIdx.x + s];
        }
        __syncthreads();
    }
    const float m = smax[0];
    float part = 0.0f;
    for (int64_t i = threadIdx.x; i < vocab; i += blockDim.x) part += expf(row[i] - m);
    ssum[threadIdx.x] = part;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (int(threadIdx.x) < s) ssum[threadIdx.x] += ssum[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        toks[blockIdx.x]  = sidx[0];
        probs[blockIdx.x] = 1.0f / ssum[0];
    }
}

} // namespace

void launch_dfly2_gemv(const float* w, const float* x, float* y,
                       int64_t n, int64_t k, hipStream_t stream) {
    hipLaunchKernelGGL(dfly2_gemv_kernel, dim3(unsigned(n)), dim3(128), 0, stream,
                       w, x, y, k);
}

void launch_dfly2_rmsnorm(const float* x, const float* gamma, float* y,
                          int n, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(dfly2_rmsnorm_kernel, dim3(1), dim3(256), 0, stream,
                       x, gamma, y, n, eps);
}

void launch_dfly2_axpy(float* y, const float* x, int64_t n, hipStream_t stream) {
    const int64_t blocks = (n + 255) / 256;
    hipLaunchKernelGGL(dfly2_axpy_kernel, dim3(unsigned(blocks)), dim3(256),
                       0, stream, y, x, n);
}

void launch_dfly2_add_bcast(float* h, const float* v, int rows, int64_t cols,
                            hipStream_t stream) {
    const int64_t blocks = (cols + 255) / 256;
    hipLaunchKernelGGL(dfly2_add_bcast_kernel,
                       dim3(unsigned(blocks), unsigned(rows)), dim3(256),
                       0, stream, h, v, cols);
}

void launch_dfly2_embed_rows(const float* emb, const int32_t* toks, float* h,
                             int rows, int64_t cols, hipStream_t stream) {
    hipLaunchKernelGGL(dfly2_embed_rows_kernel, dim3(unsigned(rows)), dim3(256),
                       0, stream, emb, toks, h, cols);
}

void launch_dfly2_swiglu(const float* g, float* u, int64_t n, hipStream_t stream) {
    const int64_t blocks = (n + 255) / 256;
    hipLaunchKernelGGL(dfly2_swiglu_kernel, dim3(unsigned(blocks)), dim3(256),
                       0, stream, g, u, n);
}

void launch_dfly2_argmax_prob(const float* logits, int rows, int64_t vocab,
                              int32_t* toks, float* probs, hipStream_t stream) {
    hipLaunchKernelGGL(dfly2_argmax_prob_kernel, dim3(unsigned(rows)), dim3(256),
                       0, stream, logits, vocab, toks, probs);
}

bool launch_dfly2_student_forward(const Dfly2DevWeights& w,
                                  const Dfly2DevCtx* ctx, int n_pairs,
                                  const Dfly2FwdGeom& g,
                                  int32_t anchor_tok, int anchor_pos,
                                  const float* anchor_hidden_dev,
                                  const float* taps_dev,
                                  Dfly2DevScratch& s, hipStream_t stream) {
    const int B = g.block_rows, hd = g.head_dim;
    const int64_t H = g.hidden, I = g.inter, V = g.vocab;
    const int n_q = g.n_q, n_kv = g.n_kv;
    const int64_t qo = int64_t(n_q) * 2 * hd, qi = int64_t(n_q) * hd;
    const int64_t ko = int64_t(n_kv) * hd;
    if (B <= 1 || B > 16 || !w.token_embd || !w.lm_head || !w.final_norm) return false;

    // Block rows: [anchor_tok, mask x (B-1)] at positions anchor_pos + r.
    int32_t h_tok[16], h_pos[16];
    for (int r = 0; r < B; ++r) {
        h_tok[r] = (r == 0) ? anchor_tok : int32_t(g.mask_token_id);
        h_pos[r] = anchor_pos + r;
    }
    // Synchronous H2D: these are pageable stack arrays.
    hipMemcpy(s.row_tok, h_tok, size_t(B) * sizeof(int32_t), hipMemcpyHostToDevice);
    hipMemcpy(s.pos_dev, h_pos, size_t(B) * sizeof(int32_t), hipMemcpyHostToDevice);

    // h = E(block tokens)
    launch_dfly2_embed_rows(w.token_embd, s.row_tok, s.h, B, H, stream);

    // Tap fusion: h += hidden_norm(fc(taps)) — exact no-op without live taps.
    if (g.has_tap_fusion && w.fc && w.hidden_norm && taps_dev) {
        launch_dfly2_gemv(w.fc, taps_dev, s.tmp, H, 5 * H, stream);
        launch_dfly2_rmsnorm(s.tmp, w.hidden_norm, s.xn, int(H), g.rms_eps, stream);
        launch_dfly2_add_bcast(s.h, s.xn, B, H, stream);
    }

    // MTP slot0 fusion: h[0] += eh_proj(e_norm(h[0]) ∥ h_norm(anchor_hidden)).
    // The checkpoint carries no scalar gate — unscaled add, host-reference parity.
    if (g.has_mtp_fusion && w.eh_proj && anchor_hidden_dev) {
        launch_dfly2_rmsnorm(s.h, w.eh_e_norm, s.cat, int(H), g.rms_eps, stream);
        launch_dfly2_rmsnorm(anchor_hidden_dev, w.eh_h_norm, s.cat + H, int(H), g.rms_eps, stream);
        launch_dfly2_gemv(w.eh_proj, s.cat, s.tmp, H, 2 * H, stream);
        launch_dfly2_axpy(s.h, s.tmp, H, stream);
    }

    for (int li = 0; li < w.n_layers; ++li) {
        const Dfly2DevLayer& L = w.layers[li];
        const Dfly2DevCtx& C = ctx[(li < n_pairs) ? li : n_pairs - 1];
        for (int r = 0; r < B; ++r) {
            launch_dfly2_rmsnorm(s.h + int64_t(r) * H, L.input_norm, s.xn, int(H), g.rms_eps, stream);
            launch_dfly2_gemv(L.q_proj, s.xn, s.qf + int64_t(r) * qo, qo, H, stream);
            launch_dfly2_gemv(L.k_proj, s.xn, s.kr + int64_t(r) * ko, ko, H, stream);
            launch_dfly2_gemv(L.v_proj, s.xn, s.vr + int64_t(r) * ko, ko, H, stream);
        }
        launch_dfly2_qkv_prepare(s.qf, s.kr, s.vr, L.q_norm, L.k_norm,
                                 s.q_gated, s.blk_k, s.blk_v, s.pos_dev,
                                 B, n_q, n_kv, hd, g.rope_dim, g.rope_theta,
                                 g.rms_eps, stream);
        launch_dfly2_qsa_attn(s.q_gated, s.blk_k, s.blk_v, C.k, C.v,
                              C.pos, C.n_pos, C.len, s.attn,
                              B, n_q, n_kv, hd, C.head_stride, C.seq_stride,
                              g.causal_block, stream);
        for (int r = 0; r < B; ++r) {
            float* hr = s.h + int64_t(r) * H;
            launch_dfly2_gemv(L.o_proj, s.attn + int64_t(r) * qi, s.tmp, H, qi, stream);
            launch_dfly2_axpy(hr, s.tmp, H, stream);
            launch_dfly2_rmsnorm(hr, L.post_attn_norm, s.xn, int(H), g.rms_eps, stream);
            launch_dfly2_gemv(L.gate_proj, s.xn, s.mlp_a, I, H, stream);
            launch_dfly2_gemv(L.up_proj, s.xn, s.mlp_b, I, H, stream);
            launch_dfly2_swiglu(s.mlp_a, s.mlp_b, I, stream);
            launch_dfly2_gemv(L.down_proj, s.mlp_b, s.tmp, H, I, stream);
            launch_dfly2_axpy(hr, s.tmp, H, stream);
        }
    }

    for (int r = 0; r < B; ++r)
        launch_dfly2_rmsnorm(s.h + int64_t(r) * H, w.final_norm,
                             s.hn + int64_t(r) * H, int(H), g.rms_eps, stream);

    // Hidden correction: hn[r] += down(silu(gate(cat)) * up(cat)),
    // cat = [norm(hn[r]) ∥ norm(E(block_tok[r-1]))], e_prev[0] = 0.
    if (g.has_hidden_correction && w.corr_gate && w.corr_up && w.corr_down) {
        for (int r = 0; r < B; ++r) {
            float* hnr = s.hn + int64_t(r) * H;
            if (r == 0) {
                hipMemsetAsync(s.e_prev, 0, size_t(H) * sizeof(float), stream);
            } else {
                launch_dfly2_embed_rows(w.token_embd, s.row_tok + (r - 1), s.e_prev, 1, H, stream);
            }
            launch_dfly2_rmsnorm(hnr, w.corr_h_norm, s.cat, int(H), g.rms_eps, stream);
            launch_dfly2_rmsnorm(s.e_prev, w.corr_e_norm, s.cat + H, int(H), g.rms_eps, stream);
            launch_dfly2_gemv(w.corr_gate, s.cat, s.mlp_a, H, 2 * H, stream);
            launch_dfly2_gemv(w.corr_up, s.cat, s.mlp_b, H, 2 * H, stream);
            launch_dfly2_swiglu(s.mlp_a, s.mlp_b, H, stream);
            launch_dfly2_gemv(w.corr_down, s.mlp_b, s.tmp, H, H, stream);
            launch_dfly2_axpy(hnr, s.tmp, H, stream);
        }
    }

    // Shared lm_head on candidate rows 1..B-1 -> argmax draft + prob.
    for (int r = 1; r < B; ++r)
        launch_dfly2_gemv(w.lm_head, s.hn + int64_t(r) * H,
                          s.logits + int64_t(r - 1) * V, V, H, stream);
    launch_dfly2_argmax_prob(s.logits, B - 1, V, s.out_tok, s.out_prob, stream);
    return true;
}

void launch_dfly2_qkv_prepare(
    const float* q_full, const float* k_raw, const float* v_raw,
    const float* q_norm, const float* k_norm,
    __half* q_gated, __half* blk_k, __half* blk_v,
    const int32_t* pos, int B, int n_q, int n_kv, int hd, int n_rot,
    float freq_base, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(dfly2_qkv_prepare_kernel, dim3(B, n_q + n_kv), dim3(32),
                       0, stream, q_full, k_raw, v_raw, q_norm, k_norm,
                       q_gated, blk_k, blk_v, pos, n_q, n_kv, hd, n_rot,
                       freq_base, eps);
}

void launch_dfly2_qsa_attn(
    const __half* q_gated, const __half* blk_k, const __half* blk_v,
    const __half* ctx_k, const __half* ctx_v,
    const int32_t* ctx_pos, int n_ctx, int ctx_len,
    float* out, int B, int n_q, int n_kv, int hd,
    int64_t ctx_head_stride, int64_t ctx_seq_stride,
    int causal_block, hipStream_t stream) {
    hipLaunchKernelGGL(dfly2_qsa_attn_kernel, dim3(B * n_q), dim3(32), 0, stream,
                       q_gated, blk_k, blk_v, ctx_k, ctx_v, ctx_pos, n_ctx,
                       ctx_len, out, B, n_q, n_kv, hd, ctx_head_stride,
                       ctx_seq_stride, causal_block);
}

} // namespace uka::kernels
