#include "uka/tree_qsa_ple.hpp"
#include "uka/rdna4_cache_hint.hpp"

#include <cmath>

namespace uka::kernels {

namespace {

constexpr int kTileKV = 8; // KV positions per LDS tile (prefix streaming)

__device__ __forceinline__ float wave32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8,  32);
    v += __shfl_xor(v, 4,  32);
    v += __shfl_xor(v, 2,  32);
    v += __shfl_xor(v, 1,  32);
    return v;
}

__device__ __forceinline__ float wave32_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8,  32));
    v = fmaxf(v, __shfl_xor(v, 4,  32));
    v = fmaxf(v, __shfl_xor(v, 2,  32));
    v = fmaxf(v, __shfl_xor(v, 1,  32));
    return v;
}

__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float silu_f(float x)    { return x / (1.0f + expf(-x)); }

struct PlePath {
    const int32_t* positions;
    const int32_t* ancestors;
    int stride;
};

__device__ __forceinline__ int tree_depth(const TreeSpec& t, int node) {
    return t.depth[node];
}

__device__ __forceinline__ int tree_depth(const PlePath& t, int node) {
    return t.positions[node] - t.positions[0];
}

__device__ __forceinline__ int tree_ancestor_at(const TreeSpec& t, int node, int, int distance) {
    for (int s = 0; s < distance; ++s) node = t.parent[node];
    return node;
}

__device__ __forceinline__ int tree_ancestor_at(const PlePath& t, int node, int depth, int distance) {
    return t.ancestors[node * t.stride + depth - distance];
}

// PLE norm value feeding conv tap k (k = 0,1,2 -> distances 9,6,3) of `node`
// at channel `c`. In-tree when depth >= distance; otherwise the committed
// history column depth + 3k (identity: committed position = base_pos -
// distance + depth).
template <typename Path>
__device__ __forceinline__ float ple_tap_source(const Path& t, int node, int k, int c,
                                                const float* norm, const float* hist,
                                                int hc_dim) {
    const int d = tree_depth(t, node);
    const int m = 9 - 3 * k;
    if (d >= m) {
        const int src = tree_ancestor_at(t, node, d, m);
        return norm[static_cast<size_t>(src) * hc_dim + c];
    }
    return hist[static_cast<size_t>(c) * 9 + d + 3 * k];
}

// ===========================================================================
// PLE front: per node compute gated + conv-normalized values.
// One 256-thread block per node; same math as the linear ple_token_step
// sequence (norm_key -> norm_query+gate -> mul_gate -> norm_conv), with the
// key RMSNorm folded in. hc <= 8 (shared gate/scale tables).
// ===========================================================================
__global__ void tree_ple_front_kernel(
    const float* __restrict__ R,     // [N, hc_dim] pre-residual (read only)
    const float* __restrict__ key,   // [N, hc_dim] raw
    const float* __restrict__ val,   // [N, H]
    const float* __restrict__ gam_k, // [hc_dim]
    const float* __restrict__ gam_q, // [hc_dim]
    const float* __restrict__ gam_c, // [hc_dim]
    float* __restrict__ gated,       // [N, hc_dim]
    float* __restrict__ norm,        // [N, hc_dim]
    int H, int hc, float eps, float inv_sqrt_H) {
    __shared__ float s_part[8];
    __shared__ float s_tmp[8];
    __shared__ float s_g[8];
    __shared__ float s_k[8];
    __shared__ float s_scale[8];
    const int node = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int hc_dim = H * hc;
    const float* rR = R   + static_cast<size_t>(node) * hc_dim;
    const float* rk = key + static_cast<size_t>(node) * hc_dim;

    // 1) per-group RMS scales of key and R
    for (int r = 0; r < hc; ++r) {
        float sa = 0.0f, sb = 0.0f;
        for (int c = tid; c < H; c += 256) {
            const float a = rk[r * H + c];
            const float b = rR[r * H + c];
            sa = fmaf(a, a, sa);
            sb = fmaf(b, b, sb);
        }
        sa = wave32_sum(sa);
        sb = wave32_sum(sb);
        if (lane == 0) { s_part[wave] = sa; s_tmp[wave] = sb; }
        __syncthreads();
        if (wave == 0) {
            const float ta = wave32_sum((lane < 8) ? s_part[lane] : 0.0f);
            const float tb = wave32_sum((lane < 8) ? s_tmp[lane]  : 0.0f);
            if (lane == 0) {
                s_k[r]     = rsqrtf(ta / float(H) + eps);
                s_scale[r] = rsqrtf(tb / float(H) + eps);
            }
        }
        __syncthreads();
    }
    // 2) gate per hc group: g = sigmoid(sign * sqrt(|key_n . qry| * rsqrt(H)))
    for (int r = 0; r < hc; ++r) {
        const float sk = s_k[r], sq = s_scale[r];
        const float* krow = rk + r * H;
        const float* rrow = rR + r * H;
        const float* gk   = gam_k + r * H;
        const float* gq   = gam_q + r * H;
        float acc = 0.0f;
        for (int c = tid; c < H; c += 256) {
            const float kn  = krow[c] * sk * gk[c];
            const float qry = rrow[c] * sq * gq[c];
            acc += kn * qry;
        }
        acc = wave32_sum(acc);
        if (lane == 0) s_part[wave] = acc;
        __syncthreads();
        if (wave == 0) {
            const float total = wave32_sum((lane < 8) ? s_part[lane] : 0.0f);
            if (lane == 0) {
                const float s    = total * inv_sqrt_H;
                const float mag  = sqrtf(fmaxf(fabsf(s), 1e-6f));
                const float sign = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
                s_g[r] = sigmoid_f(sign * mag);
            }
        }
        __syncthreads();
    }
    // 3) mul_gate
    const float* v  = val + static_cast<size_t>(node) * H;
    float*       go = gated + static_cast<size_t>(node) * hc_dim;
    for (int c = tid; c < hc_dim; c += 256) {
        go[c] = v[c % H] * s_g[c / H];
    }
    __syncthreads();
    // 4) norm_conv: norm = rms(gated) * gam_c
    float* no = norm + static_cast<size_t>(node) * hc_dim;
    for (int r = 0; r < hc; ++r) {
        const float* in = go + r * H;
        float sum = 0.0f;
        for (int c = tid; c < H; c += 256) {
            const float x = in[c];
            sum = fmaf(x, x, sum);
        }
        sum = wave32_sum(sum);
        if (lane == 0) s_part[wave] = sum;
        __syncthreads();
        if (wave == 0) {
            const float total = wave32_sum((lane < 8) ? s_part[lane] : 0.0f);
            if (lane == 0) s_scale[r] = rsqrtf(total / float(H) + eps);
        }
        __syncthreads();
        const float sc = s_scale[r];
        const float* gc = gam_c + r * H;
        float* out = no + r * H;
        for (int c = tid; c < H; c += 256) {
            out[c] = (in[c] * sc) * gc[c];
        }
        __syncthreads();
    }
}

// PLE dilated conv residual along ancestor paths. hist is read-only.
template <typename Path>
__global__ void tree_ple_conv_kernel(
    Path t,
    float* __restrict__ R,          // [N, hc_dim] inout
    const float* __restrict__ gated,
    const float* __restrict__ norm,
    const float* __restrict__ hist, // [hc_dim, 9] committed, read-only
    const float* __restrict__ w,    // [hc_dim, 4]
    int hc_dim) {
    const int c    = blockIdx.x * blockDim.x + threadIdx.x;
    const int node = blockIdx.y;
    if (c >= hc_dim) return;
    const float* wc = w + static_cast<size_t>(c) * 4;
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        sum += ple_tap_source(t, node, k, c, norm, hist, hc_dim) * wc[k];
    }
    sum += norm[static_cast<size_t>(node) * hc_dim + c] * wc[3];
    const size_t off = static_cast<size_t>(node) * hc_dim + c;
    R[off] = R[off] + (gated[off] + silu_f(sum));
}

// Accepted-path commit: replay the 9-column history advance for the accepted
// nodes (path_indices[0..n_keep) in order) + optional device ple_prev update.
__global__ void tree_ple_commit_kernel(
    TreeSpec t, int n_keep,
    const float* __restrict__ norm,
    float* __restrict__ hist,
    int32_t* __restrict__ ple_prev,
    int hc_dim) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < hc_dim) {
        float* col = hist + static_cast<size_t>(c) * 9;
        for (int r = 0; r < n_keep; ++r) {
            const int node = t.path_indices[r];
            const float xn = norm[static_cast<size_t>(node) * hc_dim + c];
            #pragma unroll
            for (int i = 0; i < 8; ++i) col[i] = col[i + 1];
            col[8] = xn;
        }
    }
    if (ple_prev && blockIdx.x == 0 && threadIdx.x == 0) {
        for (int r = 0; r < n_keep; ++r) {
            ple_prev[0] = ple_prev[1];
            ple_prev[1] = t.tokens[t.path_indices[r]];
        }
    }
}

// ===========================================================================
// QSA tree verify
// ===========================================================================

// RMSNorm + NeoX RoPE (same math as rms_norm_neox_rope_row_batch): pairs
// (lane, lane+32) for lane < n_rot/2, pos given per node. hd <= 256.
__device__ __forceinline__ void rms_norm_rope_row(
    const float* in_row, const float* gamma, __half* out_fp16,
    int hd, int n_rot, int pos, float freq_base, float eps, int lane) {
    float vals[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 32 + lane;
        vals[i] = (c < hd) ? in_row[c] : 0.0f;
        sq = fmaf(vals[i], vals[i], sq);
    }
    const float inv = rsqrtf(wave32_sum(sq) / float(hd) + eps);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 32 + lane;
        if (c < hd) vals[i] = vals[i] * inv * gamma[c];
    }
    const int half = n_rot >> 1;
    if (lane < half) {
        const float inv_freq = powf(freq_base, -2.0f * float(lane) / float(n_rot));
        float s, c;
        sincosf(float(pos) * inv_freq, &s, &c);
        const float x0 = vals[0], x1 = vals[1];
        vals[0] = x0 * c - x1 * s;
        vals[1] = x0 * s + x1 * c;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 32 + lane;
        if (c < hd) out_fp16[c] = __float2half(vals[i]);
    }
}

__global__ void tree_qsa_q_norm_rope_kernel(
    TreeSpec t,
    const float* __restrict__ q_full,
    const float* __restrict__ q_norm,
    __half* __restrict__ q_fp16,
    int n_head, int hd, int n_rot, float freq_base, float eps) {
    const int h    = blockIdx.x;
    const int node = blockIdx.y;
    const int lane = threadIdx.x;
    if (node >= t.n_nodes) return;
    const float* in_row = q_full + (static_cast<size_t>(node) * n_head + h) * (2 * hd);
    __half* out_row     = q_fp16 + (static_cast<size_t>(node) * n_head + h) * hd;
    rms_norm_rope_row(in_row, q_norm, out_row, hd, n_rot,
                      t.position_ids[node], freq_base, eps, lane);
}

__global__ void tree_qsa_k_norm_rope_append_kernel(
    TreeSpec t,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ k_norm,
    __half* __restrict__ k_tent,  // [n_kv, N, hd]
    __half* __restrict__ v_tent,
    int n_kv, int hd, int n_rot, float freq_base, float eps) {
    const int kvh  = blockIdx.x;
    const int node = blockIdx.y;
    const int lane = threadIdx.x;
    if (node >= t.n_nodes) return;
    const size_t src = (static_cast<size_t>(node) * n_kv + kvh) * hd;
    const size_t dst = (static_cast<size_t>(kvh) * t.n_nodes + node) * hd;
    rms_norm_rope_row(k_raw + src, k_norm, k_tent + dst, hd, n_rot,
                      t.position_ids[node], freq_base, eps, lane);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = i * 32 + lane;
        if (c < hd) v_tent[dst + c] = __float2half(v_raw[src + c]);
    }
}

// Per-32-block INT8 + FP16 scale tentative append (same quantization as
// qsa_k_norm_rope_append_batch_q8_kernel; RoPE requires n_rot == 64).
__global__ void tree_qsa_k_norm_rope_append_q8_kernel(
    TreeSpec t,
    const float* __restrict__ k_raw,
    const float* __restrict__ v_raw,
    const float* __restrict__ k_norm,
    int8_t* __restrict__ k_q8,   // [n_kv, N, hd]
    __half* __restrict__ k_sc,   // [n_kv, N, hd/32]
    int8_t* __restrict__ v_q8,
    __half* __restrict__ v_sc,
    int n_kv, int hd, int n_rot, float freq_base, float eps) {
    const int kvh  = blockIdx.x;
    const int node = blockIdx.y;
    const int lane = threadIdx.x;
    if (node >= t.n_nodes) return;
    const int pos = t.position_ids[node];
    const float* kin = k_raw + (static_cast<size_t>(node) * n_kv + kvh) * hd;
    const float* vin = v_raw + (static_cast<size_t>(node) * n_kv + kvh) * hd;

    float kv[8];
    float sq = 0.0f;
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        const float x = kin[b * 32 + lane];
        kv[b] = x;
        sq = fmaf(x, x, sq);
    }
    const float inv_rms = rsqrtf(wave32_sum(sq) / float(hd) + eps);
    #pragma unroll
    for (int b = 0; b < 8; ++b) kv[b] *= inv_rms * k_norm[b * 32 + lane];

    if (n_rot == 64) {
        const float theta = float(pos) * powf(freq_base, -2.0f * float(lane) / float(n_rot));
        float s, c;
        sincosf(theta, &s, &c);
        const float x0 = kv[0], x1 = kv[1];
        kv[0] = x0 * c - x1 * s;
        kv[1] = x1 * c + x0 * s;
    }

    const size_t row_idx = static_cast<size_t>(kvh) * t.n_nodes + node;
    int8_t* kq_dst = k_q8 + row_idx * hd;
    __half* ks_dst = k_sc + row_idx * 8;
    int8_t* vq_dst = v_q8 + row_idx * hd;
    __half* vs_dst = v_sc + row_idx * 8;
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        const float ka = wave32_max(fabsf(kv[b]));
        const __half kd_h = __float2half(ka / 127.0f);
        const float kdf = __half2float(kd_h);
        const float kinv = (kdf > 0.0f) ? (1.0f / kdf) : 0.0f;
        kq_dst[b * 32 + lane] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(kv[b] * kinv))));
        if (lane == 0) ks_dst[b] = kd_h;

        const float vv = vin[b * 32 + lane];
        const float va = wave32_max(fabsf(vv));
        const __half vd_h = __float2half(va / 127.0f);
        const float vdf = __half2float(vd_h);
        const float vinv = (vdf > 0.0f) ? (1.0f / vdf) : 0.0f;
        vq_dst[b * 32 + lane] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(vv * vinv))));
        if (lane == 0) vs_dst[b] = vd_h;
    }
}

// Ancestor-only tree attention (FP16 KV). Grid (n_kv, N), block gqa*32.
// Prefix [0, pos0) read-only via 8-token LDS tiles; tentative nodes scanned
// under ancestor_mask (self-inclusive).
__global__ void tree_qsa_attn_kernel(
    TreeSpec t,
    const __half* __restrict__ q_fp16,
    const float* __restrict__ q_full,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const __half* __restrict__ k_tent,
    const __half* __restrict__ v_tent,
    float* __restrict__ out_f32,
    int n_head, int n_kv, int hd, int pos0, int max_seq, float scale) {
    const int kvh  = blockIdx.x;
    const int node = blockIdx.y;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gqa  = n_head / n_kv;
    const int qh   = kvh * gqa + wave;

    __shared__ __half s_k[kTileKV][256];
    __shared__ __half s_v[kTileKV][256];

    const __half* q_ptr  = q_fp16 + (static_cast<size_t>(node) * n_head + qh) * hd;
    const __half* k_base = k_cache + static_cast<size_t>(kvh) * max_seq * hd;
    const __half* v_base = v_cache + static_cast<size_t>(kvh) * max_seq * hd;

    float q_reg[8], o_reg[8];
    const int vec_off = lane * 8;
    const uint4 q_raw = *reinterpret_cast<const uint4*>(q_ptr + vec_off);
    const __half* q_h = reinterpret_cast<const __half*>(&q_raw);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q_reg[i] = __half2float(q_h[i]) * scale;
        o_reg[i] = 0.0f;
    }

    float m = -1e30f;
    float l = 0.0f;
    const int tid = threadIdx.x;

    for (int s0 = 0; s0 < pos0; s0 += kTileKV) {
        const int n_kv_tile = min(kTileKV, pos0 - s0);
        for (int idx = tid; idx < n_kv_tile * 64; idx += blockDim.x) {
            const int is_v  = idx & 1;
            const int v_idx = idx >> 1;
            const int ti    = v_idx >> 5;
            const int c     = v_idx & 31;
            if (is_v == 0) {
                reinterpret_cast<uint4*>(s_k[ti])[c] =
                    UKA_RDNA4_QSA_KV_LOAD(reinterpret_cast<const uint4*>(k_base + static_cast<size_t>(s0 + ti) * hd) + c);
            } else {
                reinterpret_cast<uint4*>(s_v[ti])[c] =
                    UKA_RDNA4_QSA_KV_LOAD(reinterpret_cast<const uint4*>(v_base + static_cast<size_t>(s0 + ti) * hd) + c);
            }
        }
        __syncthreads();
        for (int ti = 0; ti < n_kv_tile; ++ti) {
            const uint4 k_raw = *reinterpret_cast<const uint4*>(s_k[ti] + vec_off);
            const __half* k_h = reinterpret_cast<const __half*>(&k_raw);
            float qk = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) qk = fmaf(q_reg[i], __half2float(k_h[i]), qk);
            const float score = wave32_sum(qk);

            const float m_new = fmaxf(m, score);
            const float alpha = __expf(m - m_new);
            const float p     = __expf(score - m_new);
            l = l * alpha + p;
            m = m_new;

            const uint4 v_raw = *reinterpret_cast<const uint4*>(s_v[ti] + vec_off);
            const __half* v_h = reinterpret_cast<const __half*>(&v_raw);
            #pragma unroll
            for (int i = 0; i < 8; ++i) o_reg[i] = fmaf(p, __half2float(v_h[i]), o_reg[i] * alpha);
        }
        __syncthreads();
    }

    // Tentative ancestors (self-inclusive mask).
    const uint32_t mask = t.ancestor_mask[node];
    for (int j = 0; j < t.n_nodes; ++j) {
        if (!((mask >> j) & 1u)) continue;
        const __half* krow = k_tent + (static_cast<size_t>(kvh) * t.n_nodes + j) * hd;
        const uint4 k_raw = *reinterpret_cast<const uint4*>(krow + vec_off);
        const __half* k_h = reinterpret_cast<const __half*>(&k_raw);
        float qk = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) qk = fmaf(q_reg[i], __half2float(k_h[i]), qk);
        const float score = wave32_sum(qk);

        const float m_new = fmaxf(m, score);
        const float alpha = __expf(m - m_new);
        const float p     = __expf(score - m_new);
        l = l * alpha + p;
        m = m_new;

        const __half* vrow = v_tent + (static_cast<size_t>(kvh) * t.n_nodes + j) * hd;
        const uint4 v_raw = *reinterpret_cast<const uint4*>(vrow + vec_off);
        const __half* v_h = reinterpret_cast<const __half*>(&v_raw);
        #pragma unroll
        for (int i = 0; i < 8; ++i) o_reg[i] = fmaf(p, __half2float(v_h[i]), o_reg[i] * alpha);
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const float* gate_ptr = q_full + (static_cast<size_t>(node) * n_head + qh) * (2 * hd) + hd + vec_off;
    float* out_ptr = out_f32 + (static_cast<size_t>(node) * n_head + qh) * hd + vec_off;
    #pragma unroll
    for (int i = 0; i < 8; ++i) out_ptr[i] = (o_reg[i] * inv_l) * sigmoid_f(gate_ptr[i]);
}

// Ancestor-only tree attention (per-32-block INT8 KV + hardware sudot4).
__global__ void tree_qsa_attn_q8_kernel(
    TreeSpec t,
    const __half* __restrict__ q_fp16,
    const float* __restrict__ q_full,
    const int8_t* __restrict__ k_q8,
    const __half* __restrict__ k_sc,
    const int8_t* __restrict__ v_q8,
    const __half* __restrict__ v_sc,
    const int8_t* __restrict__ k_tent_q8,
    const __half* __restrict__ k_tent_sc,
    const int8_t* __restrict__ v_tent_q8,
    const __half* __restrict__ v_tent_sc,
    float* __restrict__ out_f32,
    int n_head, int n_kv, int hd, int pos0, int max_seq, float scale) {
    const int kvh  = blockIdx.x;
    const int node = blockIdx.y;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gqa  = n_head / n_kv;
    const int qh   = kvh * gqa + wave;

    __shared__ int8_t s_k[kTileKV][256];
    __shared__ int8_t s_v[kTileKV][256];
    __shared__ float  s_ks[kTileKV][8];
    __shared__ float  s_vs[kTileKV][8];

    const int8_t* kq_base = k_q8 + static_cast<size_t>(kvh) * max_seq * hd;
    const __half* ks_base = k_sc + static_cast<size_t>(kvh) * max_seq * 8;
    const int8_t* vq_base = v_q8 + static_cast<size_t>(kvh) * max_seq * hd;
    const __half* vs_base = v_sc + static_cast<size_t>(kvh) * max_seq * 8;
    const int vec_off = lane * 8;
    const int blk     = lane >> 2;

    // Per-32-block int8 quantization of q*scale (same as the linear q8 path).
    const __half* q_ptr = q_fp16 + (static_cast<size_t>(node) * n_head + qh) * hd;
    const uint4 q_raw = *reinterpret_cast<const uint4*>(q_ptr + vec_off);
    const __half* q_h = reinterpret_cast<const __half*>(&q_raw);
    float qf[8];
    float q_amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        qf[i] = __half2float(q_h[i]) * scale;
        q_amax = fmaxf(q_amax, fabsf(qf[i]));
    }
    q_amax = fmaxf(q_amax, __shfl_xor(q_amax, 1, 32));
    q_amax = fmaxf(q_amax, __shfl_xor(q_amax, 2, 32));
    const float q_d   = q_amax * (1.0f / 127.0f);
    const float q_inv = (q_amax > 0.0f) ? (127.0f / q_amax) : 0.0f;
    auto pack4_i8 = [&](float a, float b, float c, float d) -> int32_t {
        uint32_t b0 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(a * q_inv)))));
        uint32_t b1 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(b * q_inv)))));
        uint32_t b2 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(c * q_inv)))));
        uint32_t b3 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(d * q_inv)))));
        return static_cast<int32_t>(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    };
    const int32_t q_i0 = pack4_i8(qf[0], qf[1], qf[2], qf[3]);
    const int32_t q_i1 = pack4_i8(qf[4], qf[5], qf[6], qf[7]);

    float o_reg[8], m = -1e30f, l = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) o_reg[i] = 0.0f;

    const int tid = threadIdx.x;
    for (int s0 = 0; s0 < pos0; s0 += kTileKV) {
        const int n_kv_tile = min(kTileKV, pos0 - s0);
        for (int idx = tid; idx < n_kv_tile * 16; idx += blockDim.x) {
            const int ti  = idx >> 4;
            const int c16 = (idx & 15) << 4;
            const size_t pos = static_cast<size_t>(s0 + ti);
            *reinterpret_cast<uint4*>(&s_k[ti][c16]) = UKA_RDNA4_QSA_KV_LOAD(reinterpret_cast<const uint4*>(kq_base + pos * hd + c16));
            if ((c16 & 31) == 0) s_ks[ti][c16 >> 5] = __half2float(ks_base[pos * 8 + (c16 >> 5)]);
        }
        for (int idx = tid; idx < n_kv_tile * 16; idx += blockDim.x) {
            const int ti  = idx >> 4;
            const int c16 = (idx & 15) << 4;
            const size_t pos = static_cast<size_t>(s0 + ti);
            *reinterpret_cast<uint4*>(&s_v[ti][c16]) = UKA_RDNA4_QSA_KV_LOAD(reinterpret_cast<const uint4*>(vq_base + pos * hd + c16));
            if ((c16 & 31) == 0) s_vs[ti][c16 >> 5] = __half2float(vs_base[pos * 8 + (c16 >> 5)]);
        }
        __syncthreads();
        for (int ti = 0; ti < n_kv_tile; ++ti) {
            const uint2 k_u2 = *reinterpret_cast<const uint2*>(&s_k[ti][vec_off]);
            const uint2 v_u2 = *reinterpret_cast<const uint2*>(&s_v[ti][vec_off]);
            const int8_t* v_i8 = reinterpret_cast<const int8_t*>(&v_u2);
            const float ks = s_ks[ti][blk];
            const float vs = s_vs[ti][blk];
            int32_t dot_i = __builtin_amdgcn_sudot4(true, q_i0, true, static_cast<int32_t>(k_u2.x), 0, false);
            dot_i = __builtin_amdgcn_sudot4(true, q_i1, true, static_cast<int32_t>(k_u2.y), dot_i, false);
            const float score = wave32_sum(float(dot_i) * (q_d * ks));
            const float m_new = fmaxf(m, score);
            const float alpha = __expf(m - m_new);
            const float p     = __expf(score - m_new);
            l = l * alpha + p;
            m = m_new;
            const float pv = p * vs;
            #pragma unroll
            for (int i = 0; i < 8; ++i) o_reg[i] = fmaf(pv, float(v_i8[i]), o_reg[i] * alpha);
        }
        __syncthreads();
    }

    // Tentative ancestors (int8 rows + per-32 scales).
    const uint32_t mask = t.ancestor_mask[node];
    const size_t n_nodes = static_cast<size_t>(t.n_nodes);
    for (int j = 0; j < t.n_nodes; ++j) {
        if (!((mask >> j) & 1u)) continue;
        const size_t row = static_cast<size_t>(kvh) * n_nodes + j;
        const uint2 k_u2 = *reinterpret_cast<const uint2*>(k_tent_q8 + row * hd + vec_off);
        const uint2 v_u2 = *reinterpret_cast<const uint2*>(v_tent_q8 + row * hd + vec_off);
        const int8_t* v_i8 = reinterpret_cast<const int8_t*>(&v_u2);
        const float ks = __half2float(k_tent_sc[row * 8 + blk]);
        const float vs = __half2float(v_tent_sc[row * 8 + blk]);
        int32_t dot_i = __builtin_amdgcn_sudot4(true, q_i0, true, static_cast<int32_t>(k_u2.x), 0, false);
        dot_i = __builtin_amdgcn_sudot4(true, q_i1, true, static_cast<int32_t>(k_u2.y), dot_i, false);
        const float score = wave32_sum(float(dot_i) * (q_d * ks));
        const float m_new = fmaxf(m, score);
        const float alpha = __expf(m - m_new);
        const float p     = __expf(score - m_new);
        l = l * alpha + p;
        m = m_new;
        const float pv = p * vs;
        #pragma unroll
        for (int i = 0; i < 8; ++i) o_reg[i] = fmaf(pv, float(v_i8[i]), o_reg[i] * alpha);
    }

    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    const float* gate_ptr = q_full + (static_cast<size_t>(node) * n_head + qh) * (2 * hd) + hd + vec_off;
    float* out_ptr = out_f32 + (static_cast<size_t>(node) * n_head + qh) * hd + vec_off;
    #pragma unroll
    for (int i = 0; i < 8; ++i) out_ptr[i] = (o_reg[i] * inv_l) * sigmoid_f(gate_ptr[i]);
}

// Compact commits: tentative row of path_indices[r] -> committed pos0 + r.
__global__ void tree_qsa_commit_kv_kernel(
    TreeSpec t, int n_keep,
    const __half* __restrict__ k_tent,
    const __half* __restrict__ v_tent,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    int n_kv, int hd, int pos0, int max_seq) {
    const int kvh  = blockIdx.x;
    const int r    = blockIdx.y;
    const int lane = threadIdx.x;
    if (r >= n_keep) return;
    const int node = t.path_indices[r];
    const size_t src = (static_cast<size_t>(kvh) * t.n_nodes + node) * hd;
    const size_t dst = (static_cast<size_t>(kvh) * max_seq + pos0 + r) * hd;
    const uint4* ks = reinterpret_cast<const uint4*>(k_tent + src);
    const uint4* vs = reinterpret_cast<const uint4*>(v_tent + src);
    uint4* kd = reinterpret_cast<uint4*>(k_cache + dst);
    uint4* vd = reinterpret_cast<uint4*>(v_cache + dst);
    for (int i = lane; i < hd / 8; i += 32) {
        kd[i] = ks[i];
        vd[i] = vs[i];
    }
}

__global__ void tree_qsa_commit_kv_q8_kernel(
    TreeSpec t, int n_keep,
    const int8_t* __restrict__ k_tent_q8, const __half* __restrict__ k_tent_sc,
    const int8_t* __restrict__ v_tent_q8, const __half* __restrict__ v_tent_sc,
    int8_t* __restrict__ k_q8, __half* __restrict__ k_sc,
    int8_t* __restrict__ v_q8, __half* __restrict__ v_sc,
    int n_kv, int hd, int pos0, int max_seq) {
    const int kvh  = blockIdx.x;
    const int r    = blockIdx.y;
    const int lane = threadIdx.x;
    if (r >= n_keep) return;
    const int node = t.path_indices[r];
    const size_t srow = static_cast<size_t>(kvh) * t.n_nodes + node;
    const size_t drow = static_cast<size_t>(kvh) * max_seq + pos0 + r;
    const uint4* kqs = reinterpret_cast<const uint4*>(k_tent_q8 + srow * hd);
    const uint4* vqs = reinterpret_cast<const uint4*>(v_tent_q8 + srow * hd);
    uint4* kqd = reinterpret_cast<uint4*>(k_q8 + drow * hd);
    uint4* vqd = reinterpret_cast<uint4*>(v_q8 + drow * hd);
    for (int i = lane; i < hd / 16; i += 32) {
        kqd[i] = kqs[i];
        vqd[i] = vqs[i];
    }
    if (lane == 0) {
        *reinterpret_cast<uint4*>(k_sc + drow * 8) = *reinterpret_cast<const uint4*>(k_tent_sc + srow * 8);
        *reinterpret_cast<uint4*>(v_sc + drow * 8) = *reinterpret_cast<const uint4*>(v_tent_sc + srow * 8);
    }
}

} // namespace

// ===========================================================================
// Host entry points
// ===========================================================================

void tree_ple_contexts(const TreeSpec& t, const int32_t committed[2],
                       int32_t eos, int32_t* ctx) {
    for (int i = 0; i < t.n_nodes; ++i) {
        ctx[i * 3 + 0] = t.tokens[i];
        bool cut = false;
        for (int s = 1; s <= 2; ++s) {
            int32_t tok = -1;
            if (!cut) {
                if (t.depth[i] >= s) {
                    int j = i;
                    for (int m = 0; m < s; ++m) j = t.parent[j];
                    tok = t.tokens[j];
                } else {
                    tok = committed[s - t.depth[i] - 1]; // committed distance 1..2
                }
                cut = (tok < 0) || (tok == eos);
            }
            ctx[i * 3 + s] = cut ? eos : tok;
        }
    }
}

void launch_tree_ple_postops(const TreeSpec& t,
                             float* R, const float* key, const float* val,
                             const float* gam_k, const float* gam_q, const float* gam_c,
                             const float* conv_w, const float* hist,
                             float* gated, float* norm,
                             int H, int hc, float eps, hipStream_t st) {
    const int hc_dim = H * hc;
    const float inv_sqrt_H = 1.0f / std::sqrt(float(H));
    tree_ple_front_kernel<<<t.n_nodes, 256, 0, st>>>(
        R, key, val, gam_k, gam_q, gam_c, gated, norm, H, hc, eps, inv_sqrt_H);
    tree_ple_conv_kernel<<<dim3((hc_dim + 255) / 256, t.n_nodes), 256, 0, st>>>(
        t, R, gated, norm, hist, conv_w, hc_dim);
}

void launch_tree_ple_conv(const TreeSpec& t,
                          float* R, const float* gated, const float* norm,
                          const float* hist, const float* conv_w,
                          int hc_dim, hipStream_t st) {
    tree_ple_conv_kernel<<<dim3((hc_dim + 255) / 256, t.n_nodes), 256, 0, st>>>(
        t, R, gated, norm, hist, conv_w, hc_dim);
}

void launch_tree_ple_conv(const int32_t* positions, const int32_t* ancestors, int stride,
                          float* R, const float* gated, const float* norm,
                          const float* hist, const float* conv_w,
                          int nodes, int hc_dim, hipStream_t st) {
    tree_ple_conv_kernel<<<dim3((hc_dim + 255) / 256, nodes), 256, 0, st>>>(
        PlePath{positions, ancestors, stride}, R, gated, norm, hist, conv_w, hc_dim);
}

void launch_tree_ple_commit(const TreeSpec& t, int n_keep,
                            const float* norm, float* hist,
                            int32_t* ple_prev, int hc_dim, hipStream_t st) {
    if (n_keep <= 0) return;
    tree_ple_commit_kernel<<<(hc_dim + 255) / 256, 256, 0, st>>>(
        t, n_keep, norm, hist, ple_prev, hc_dim);
}

void launch_tree_qsa_q_norm_rope(const TreeSpec& t,
                                 const float* q_full, const float* q_norm,
                                 __half* q_fp16,
                                 int n_head, int hd, int n_rot,
                                 float freq_base, float eps, hipStream_t st) {
    tree_qsa_q_norm_rope_kernel<<<dim3(n_head, t.n_nodes), 32, 0, st>>>(
        t, q_full, q_norm, q_fp16, n_head, hd, n_rot, freq_base, eps);
}

void launch_tree_qsa_k_norm_rope_append(const TreeSpec& t,
                                        const float* k_raw, const float* v_raw,
                                        const float* k_norm,
                                        __half* k_tent, __half* v_tent,
                                        int n_kv, int hd, int n_rot,
                                        float freq_base, float eps, hipStream_t st) {
    tree_qsa_k_norm_rope_append_kernel<<<dim3(n_kv, t.n_nodes), 32, 0, st>>>(
        t, k_raw, v_raw, k_norm, k_tent, v_tent, n_kv, hd, n_rot, freq_base, eps);
}

void launch_tree_qsa_k_norm_rope_append_q8(const TreeSpec& t,
                                           const float* k_raw, const float* v_raw,
                                           const float* k_norm,
                                           int8_t* k_q8, __half* k_sc,
                                           int8_t* v_q8, __half* v_sc,
                                           int n_kv, int hd, int n_rot,
                                           float freq_base, float eps, hipStream_t st) {
    tree_qsa_k_norm_rope_append_q8_kernel<<<dim3(n_kv, t.n_nodes), 32, 0, st>>>(
        t, k_raw, v_raw, k_norm, k_q8, k_sc, v_q8, v_sc, n_kv, hd, n_rot, freq_base, eps);
}

void launch_tree_qsa_attn_gated(const TreeSpec& t,
                                const __half* q_fp16, const float* q_full,
                                const __half* k_cache, const __half* v_cache,
                                const __half* k_tent, const __half* v_tent,
                                float* out_f32,
                                int n_head, int n_kv, int hd,
                                int pos0, int max_seq, float scale,
                                hipStream_t st) {
    const int gqa = n_head / n_kv;
    tree_qsa_attn_kernel<<<dim3(n_kv, t.n_nodes), gqa * 32, 0, st>>>(
        t, q_fp16, q_full, k_cache, v_cache, k_tent, v_tent,
        out_f32, n_head, n_kv, hd, pos0, max_seq, scale);
}

void launch_tree_qsa_attn_gated_q8(const TreeSpec& t,
                                   const __half* q_fp16, const float* q_full,
                                   const int8_t* k_q8, const __half* k_sc,
                                   const int8_t* v_q8, const __half* v_sc,
                                   const int8_t* k_tent_q8, const __half* k_tent_sc,
                                   const int8_t* v_tent_q8, const __half* v_tent_sc,
                                   float* out_f32,
                                   int n_head, int n_kv, int hd,
                                   int pos0, int max_seq, float scale,
                                   hipStream_t st) {
    const int gqa = n_head / n_kv;
    tree_qsa_attn_q8_kernel<<<dim3(n_kv, t.n_nodes), gqa * 32, 0, st>>>(
        t, q_fp16, q_full, k_q8, k_sc, v_q8, v_sc,
        k_tent_q8, k_tent_sc, v_tent_q8, v_tent_sc,
        out_f32, n_head, n_kv, hd, pos0, max_seq, scale);
}

void launch_tree_qsa_commit_kv(const TreeSpec& t, int n_keep,
                               const __half* k_tent, const __half* v_tent,
                               __half* k_cache, __half* v_cache,
                               int n_kv, int hd, int pos0, int max_seq,
                               hipStream_t st) {
    if (n_keep <= 0) return;
    tree_qsa_commit_kv_kernel<<<dim3(n_kv, n_keep), 32, 0, st>>>(
        t, n_keep, k_tent, v_tent, k_cache, v_cache, n_kv, hd, pos0, max_seq);
}

void launch_tree_qsa_commit_kv_q8(const TreeSpec& t, int n_keep,
                                  const int8_t* k_tent_q8, const __half* k_tent_sc,
                                  const int8_t* v_tent_q8, const __half* v_tent_sc,
                                  int8_t* k_q8, __half* k_sc,
                                  int8_t* v_q8, __half* v_sc,
                                  int n_kv, int hd, int pos0, int max_seq,
                                  hipStream_t st) {
    if (n_keep <= 0) return;
    tree_qsa_commit_kv_q8_kernel<<<dim3(n_kv, n_keep), 32, 0, st>>>(
        t, n_keep, k_tent_q8, k_tent_sc, v_tent_q8, v_tent_sc,
        k_q8, k_sc, v_q8, v_sc, n_kv, hd, pos0, max_seq);
}

} // namespace uka::kernels
