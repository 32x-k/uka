#include "uka/dflash2.hpp"
#include "uka/rdna4_cache_hint.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

namespace uka::kernels {

namespace {

__device__ __forceinline__ float wave32_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v += __shfl_xor(v, mask, 32);
    return v;
}

__device__ __forceinline__ float wave32_max(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) v = fmaxf(v, __shfl_xor(v, mask, 32));
    return v;
}

__device__ __forceinline__ uint32_t wave32_min_u32(uint32_t v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        uint32_t o = __shfl_xor(v, mask, 32);
        if (o < v) v = o;
    }
    return v;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ float fp16_bits_to_f32(uint16_t bits) {
    __half h;
    *reinterpret_cast<uint16_t*>(&h) = bits;
    return __half2float(h);
}

__device__ __forceinline__ void q5k_scale_min(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);
    }
}

__device__ __forceinline__ float dequant_q5k_at(const BlockQ5_K& blk, int idx) {
    const int sub = (idx >> 5) & 7;
    const int j = idx & 31;
    uint8_t sc = 0, mn = 0;
    q5k_scale_min(sub, blk.scales, sc, mn);
    const uint8_t qb = blk.qs[(sub >> 1) * 32 + j];
    const uint32_t code4 = (sub & 1) ? (qb >> 4) : (qb & 0x0Fu);
    const uint32_t hi = ((blk.qh[j] >> sub) & 1u) << 4;
    return fp16_bits_to_f32(blk.d) * float(sc) * float(code4 | hi) -
           fp16_bits_to_f32(blk.dmin) * float(mn);
}

__global__ void embed_q5_k_batch_kernel(
    const BlockQ5_K* __restrict__ emb,
    const int32_t* __restrict__ token_ids,
    float* __restrict__ out,
    int T, int H) {
    const int t = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || idx >= H) return;
    const int32_t tok = token_ids[t];
    const int nb = H >> 8;
    const BlockQ5_K& blk = emb[static_cast<size_t>(tok) * nb + (idx >> 8)];
    out[static_cast<size_t>(t) * H + idx] = dequant_q5k_at(blk, idx & 255);
}

__global__ void dflash2_stream_mean_kernel(
    const float* __restrict__ R_hc,
    float* __restrict__ captured,
    int rows, int H, int slot_idx, int n_slots) {
    const int quads = H >> 2;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * quads) return;
    const int row = idx / quads;
    const int col4 = (idx % quads) << 2;
    const float* src = R_hc + static_cast<size_t>(row) * (4 * H);
    const float4 s0 = *reinterpret_cast<const float4*>(src + 0 * H + col4);
    const float4 s1 = *reinterpret_cast<const float4*>(src + 1 * H + col4);
    const float4 s2 = *reinterpret_cast<const float4*>(src + 2 * H + col4);
    const float4 s3 = *reinterpret_cast<const float4*>(src + 3 * H + col4);
    float4 mean;
    mean.x = 0.25f * ((s0.x + s1.x) + (s2.x + s3.x));
    mean.y = 0.25f * ((s0.y + s1.y) + (s2.y + s3.y));
    mean.z = 0.25f * ((s0.z + s1.z) + (s2.z + s3.z));
    mean.w = 0.25f * ((s0.w + s1.w) + (s2.w + s3.w));
    float* dst = captured + static_cast<size_t>(row) * (n_slots * H) + static_cast<size_t>(slot_idx) * H + col4;
    *reinterpret_cast<float4*>(dst) = mean;
}

// 1 wave (32 threads) per (head, row), hd = 128 (4 elements/lane)
__global__ void dflash2_context_kv_write_kernel(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ k_norm,
    __half* __restrict__ ring_k,
    __half* __restrict__ ring_v,
    int rows, int start_pos, int n_kv, int hd, int window, float rope_theta, float eps,
    int rope_start_pos, int row_stride) {
    const int kvh  = blockIdx.x;
    const int row  = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    if (row >= rows || kvh >= n_kv) return;

    const int pos  = start_pos + row;
    const int rope_pos = (rope_start_pos >= 0 ? rope_start_pos : start_pos) + row;
    const int slot = pos % window;
    const float* ks = k_in + static_cast<size_t>(row) * row_stride + static_cast<size_t>(kvh) * hd;
    const float* vs = v_in + static_cast<size_t>(row) * row_stride + static_cast<size_t>(kvh) * hd;
    __half* kd = ring_k + (static_cast<size_t>(kvh) * window + slot) * hd;
    __half* vd = ring_v + (static_cast<size_t>(kvh) * window + slot) * hd;

    float k0 = ks[lane],      k1 = ks[lane + 32];
    float k2 = ks[lane + 64], k3 = ks[lane + 96];
    float sq = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
    float inv_rms = rsqrtf(wave32_sum(sq) * (1.0f / 128.0f) + eps);

    k0 *= inv_rms * k_norm[lane];
    k1 *= inv_rms * k_norm[lane + 32];
    k2 *= inv_rms * k_norm[lane + 64];
    k3 *= inv_rms * k_norm[lane + 96];

    // NeoX half-split RoPE: pair (lane, lane+64) and (lane+32, lane+96)
    float inv_f0 = powf(rope_theta, -2.0f * float(lane)      / 128.0f);
    float inv_f1 = powf(rope_theta, -2.0f * float(lane + 32) / 128.0f);
    float c0, s0, c1, s1;
    sincosf(float(rope_pos) * inv_f0, &s0, &c0);
    sincosf(float(rope_pos) * inv_f1, &s1, &c1);

    kd[lane]      = __float2half(k0 * c0 - k2 * s0);
    kd[lane + 64] = __float2half(k2 * c0 + k0 * s0);
    kd[lane + 32] = __float2half(k1 * c1 - k3 * s1);
    kd[lane + 96] = __float2half(k3 * c1 + k1 * s1);

    vd[lane]      = __float2half(vs[lane]);
    vd[lane + 32] = __float2half(vs[lane + 32]);
    vd[lane + 64] = __float2half(vs[lane + 64]);
    vd[lane + 96] = __float2half(vs[lane + 96]);
}

__global__ void dflash2_store_projected_kv_kernel(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    float* __restrict__ interleaved_out,
    int rows, int width) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int vec_width = width >> 2;
    if (idx >= rows * vec_width) return;
    const int row = idx / vec_width;
    const int col4 = (idx % vec_width) << 2;
    const float4 k = *reinterpret_cast<const float4*>(k_in + static_cast<size_t>(row) * width + col4);
    const float4 v = *reinterpret_cast<const float4*>(v_in + static_cast<size_t>(row) * width + col4);
    float* dst = interleaved_out + static_cast<size_t>(row) * 2 * width + col4;
    *reinterpret_cast<float4*>(dst) = k;
    *reinterpret_cast<float4*>(dst + width) = v;
}

__global__ void dflash2_conv_pre_kernel(
    const float* __restrict__ input,
    const float* __restrict__ dynamic,
    const float* __restrict__ base,
    float* __restrict__ output,
    int B, int H) {
    const int quads = H >> 2;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * quads) return;
    const int row = idx / quads;
    const int q_in_row = idx % quads;
    const int ch = q_in_row << 2;
    const int conv_groups = H >> 4;
    const int dyn_width = conv_groups << 2;
    const int cg = q_in_row >> 2;

    const float4 x0 = reinterpret_cast<const float4*>(input)[idx];
    const float4 b0 = *reinterpret_cast<const float4*>(base + ch);
    const float  d0 = dynamic[row * dyn_width + cg];
    float4 val;
    val.x = x0.x * (b0.x + d0);
    val.y = x0.y * (b0.y + d0);
    val.z = x0.z * (b0.z + d0);
    val.w = x0.w * (b0.w + d0);
    if (row > 0) {
        const float4 x1 = *reinterpret_cast<const float4*>(input + static_cast<size_t>(row - 1) * H + ch);
        const float4 b1 = *reinterpret_cast<const float4*>(base + H + ch);
        const float  d1 = dynamic[row * dyn_width + conv_groups + cg];
        val.x = fmaf(x1.x, b1.x + d1, val.x);
        val.y = fmaf(x1.y, b1.y + d1, val.y);
        val.z = fmaf(x1.z, b1.z + d1, val.z);
        val.w = fmaf(x1.w, b1.w + d1, val.w);
    }
    reinterpret_cast<float4*>(output)[idx] = val;
}

// Fused post-conv + residual + RMSNorm: 1 block (256 threads) per row r in 0..B-1
__global__ void dflash2_conv_post_rms_kernel(
    const float* __restrict__ proj,
    const float* __restrict__ dynamic,
    const float* __restrict__ base,
    const float* __restrict__ residual,
    const float* __restrict__ norm_w,
    float* __restrict__ res_out,
    float* __restrict__ norm_out,
    int B, int H, float eps) {
    __shared__ float s_part[8];
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    if (row >= B) return;

    const int conv_groups = H >> 4;
    const int dyn_width   = conv_groups << 2;
    const float* p0_row   = proj + static_cast<size_t>(row) * H;
    const float* p1_row   = (row > 0) ? (proj + static_cast<size_t>(row - 1) * H) : nullptr;
    const float* r_row    = residual + static_cast<size_t>(row) * H;
    const float* dyn_row  = dynamic + static_cast<size_t>(row) * dyn_width;
    const float* base2    = base + 2 * H;
    const float* base3    = base + 3 * H;
    float* dst_r          = res_out + static_cast<size_t>(row) * H;
    float* dst_n          = norm_out + static_cast<size_t>(row) * H;

    float sq_sum = 0.0f;
    for (int c = tid; c < H; c += 256) {
        const int cg = c >> 4;
        float v = fmaf(p0_row[c], base2[c] + dyn_row[2 * conv_groups + cg], r_row[c]);
        if (p1_row) {
            v = fmaf(p1_row[c], base3[c] + dyn_row[3 * conv_groups + cg], v);
        }
        dst_r[c] = v;
        sq_sum = fmaf(v, v, sq_sum);
    }
    sq_sum = wave32_sum(sq_sum);
    if (lane == 0) s_part[wave] = sq_sum;
    __syncthreads();
    const float inv_rms = rsqrtf(wave32_sum((lane < 8) ? s_part[lane] : 0.0f) / float(H) + eps);
    for (int c = tid; c < H; c += 256) {
        dst_n[c] = dst_r[c] * inv_rms * norm_w[c];
    }
}

// Grid: (n_head + n_kv, B), Block: (32) -> 1 wave per head per row (hd = 128)
__global__ void dflash2_qkv_prepare_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    __half* __restrict__ q_out,
    __half* __restrict__ k_blk,
    __half* __restrict__ v_blk,
    int B, const int32_t* __restrict__ base_pos_ptr, int n_head, int n_kv, int hd, float rope_theta, float eps) {
    const int task = blockIdx.x;
    const int row  = blockIdx.y;
    const int lane = threadIdx.x;
    if (row >= B) return;

    const int pos = (*base_pos_ptr) + row;
    const bool is_q = (task < n_head);
    const int h = is_q ? task : (task - n_head);

    const float* src = is_q
        ? (q_in + (static_cast<size_t>(row) * n_head + h) * hd)
        : (k_in + (static_cast<size_t>(row) * n_kv   + h) * hd);
    const float* nw  = is_q ? q_norm : k_norm;
    __half* dst = is_q
        ? (q_out + (static_cast<size_t>(row) * n_head + h) * hd)
        : (k_blk + (static_cast<size_t>(row) * n_kv   + h) * hd);

    float x0 = src[lane],      x1 = src[lane + 32];
    float x2 = src[lane + 64], x3 = src[lane + 96];
    float inv_rms = rsqrtf(wave32_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3) * (1.0f / 128.0f) + eps);
    x0 *= inv_rms * nw[lane];
    x1 *= inv_rms * nw[lane + 32];
    x2 *= inv_rms * nw[lane + 64];
    x3 *= inv_rms * nw[lane + 96];

    float inv_f0 = powf(rope_theta, -2.0f * float(lane)      / 128.0f);
    float inv_f1 = powf(rope_theta, -2.0f * float(lane + 32) / 128.0f);
    float c0, s0, c1, s1;
    sincosf(float(pos) * inv_f0, &s0, &c0);
    sincosf(float(pos) * inv_f1, &s1, &c1);

    dst[lane]      = __float2half(x0 * c0 - x2 * s0);
    dst[lane + 64] = __float2half(x2 * c0 + x0 * s0);
    dst[lane + 32] = __float2half(x1 * c1 - x3 * s1);
    dst[lane + 96] = __float2half(x3 * c1 + x1 * s1);

    if (!is_q) {
        const float* vs = v_in  + (static_cast<size_t>(row) * n_kv + h) * hd;
        __half*      vd = v_blk + (static_cast<size_t>(row) * n_kv + h) * hd;
        vd[lane]      = __float2half(vs[lane]);
        vd[lane + 32] = __float2half(vs[lane + 32]);
        vd[lane + 64] = __float2half(vs[lane + 64]);
        vd[lane + 96] = __float2half(vs[lane + 96]);
    }
}

// Non-causal Sliding Window Attention: Grid (n_kv = 8, B = 8 or 16) = 64 or 128 blocks, Block (4 * 32 = 128 threads, GQA=4, HD=128)
// 8-KV-tiled LDS with 128-bit uint4 loads -> attends to [ring_KV (<=2048), blk_KV (B)]!
constexpr int kDFlash2SplitMinContext = 256;

template<bool Split>
__global__ void dflash2_attn_kernel(
    const __half* __restrict__ q_fp16,
    const __half* __restrict__ ring_k,
    const __half* __restrict__ ring_v,
    const __half* __restrict__ blk_k,
    const __half* __restrict__ blk_v,
    float* __restrict__ out_f32,
    int B, const int32_t* __restrict__ cache_len_ptr, int n_head, int n_kv, int hd, int window, int causal_block,
    float* __restrict__ partial, int packed_ring) {
    constexpr int kTileKV = 8;
    constexpr float kScale = 0.08838834765f; // 1 / sqrt(128)
    const int cache_len = *cache_len_ptr;
    const int kvh  = blockIdx.x;
    const int row  = blockIdx.y;
    const int tid  = threadIdx.x; // 0..127
    const int wave = tid >> 5;    // 0..3 (GQA = 4)
    const int lane = tid & 31;    // 0..31 (4 elements per lane -> 128)
    const int gqa  = n_head / n_kv;
    const int groups = gqa / 4;
    const int split = Split ? blockIdx.z / groups : 0;
    const bool split_context = Split && (packed_ring || cache_len >= kDFlash2SplitMinContext);
    if (!split_context && split != 0) return;
    const int qh = kvh * gqa + (blockIdx.z % groups) * 4 + wave;

    __shared__ __half s_k[kTileKV][128];
    __shared__ __half s_v[kTileKV][128];

    const int vec_off = lane * 4;
    const __half* q_ptr = q_fp16 + (static_cast<size_t>(row) * n_head + qh) * hd + vec_off;
    const uint2 q_raw = *reinterpret_cast<const uint2*>(q_ptr);
    const __half* q_h = reinterpret_cast<const __half*>(&q_raw);
    float q_reg[4], o_reg[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        q_reg[i] = __half2float(q_h[i]) * kScale;
        o_reg[i] = 0.0f;
    }

    float m = -1e30f;
    float l = 0.0f;

    const __half* rk_base = ring_k + static_cast<size_t>(kvh) * window * hd;
    const __half* rv_base = ring_v + static_cast<size_t>(kvh) * window * hd;

    const int q_pos   = cache_len + row;
    int ctx_beg = packed_ring ? 0 : ((q_pos >= window - 1) ? (q_pos - (window - 1)) : 0);
    int ctx_end = packed_ring ? window : cache_len;
    if (split_context) {
        const int length = ctx_end - ctx_beg;
        ctx_end = ctx_beg + length * (split + 1) / kDFlash2AttentionSplits;
        ctx_beg += length * split / kDFlash2AttentionSplits;
    }

    // 1. Context KV in ring buffer [ctx_beg .. ctx_end)
    for (int p0 = ctx_beg; p0 < ctx_end; p0 += kTileKV) {
        const int n_tile = min(kTileKV, ctx_end - p0);
        // Zero-divergence wave-separated K/V load: waves 0..1 load K, waves 2..3 load V
        if (tid < 64) {
            for (int v_idx = tid; v_idx < n_tile * 16; v_idx += 64) {
                const int ti = v_idx >> 4;
                const int c  = v_idx & 15;
                const int slot = (p0 + ti) % window;
                reinterpret_cast<uint4*>(s_k[ti])[c] =
                    reinterpret_cast<const uint4*>(rk_base + static_cast<size_t>(slot) * hd)[c];
            }
        } else {
            for (int v_idx = tid - 64; v_idx < n_tile * 16; v_idx += 64) {
                const int ti = v_idx >> 4;
                const int c  = v_idx & 15;
                const int slot = (p0 + ti) % window;
                reinterpret_cast<uint4*>(s_v[ti])[c] =
                    reinterpret_cast<const uint4*>(rv_base + static_cast<size_t>(slot) * hd)[c];
            }
        }
        __syncthreads();

        for (int ti = 0; ti < n_tile; ++ti) {
            const uint2 k_raw = *reinterpret_cast<const uint2*>(s_k[ti] + vec_off);
            const uint2 v_raw = *reinterpret_cast<const uint2*>(s_v[ti] + vec_off);
            const __half* k_h = reinterpret_cast<const __half*>(&k_raw);
            const __half* v_h = reinterpret_cast<const __half*>(&v_raw);
            float qk = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) qk = fmaf(q_reg[i], __half2float(k_h[i]), qk);
            const float score = wave32_sum(qk);
            const float m_new = fmaxf(m, score);
            const float alpha = __expf(m - m_new);
            const float p     = __expf(score - m_new);
            l = l * alpha + p;
            m = m_new;
            #pragma unroll
            for (int i = 0; i < 4; ++i) o_reg[i] = fmaf(p, __half2float(v_h[i]), o_reg[i] * alpha);
        }
        __syncthreads();
    }

    // 2. Non-causal Block KV [0 .. B)
    const int block_rows = (!split_context || split == kDFlash2AttentionSplits - 1) ? B : 0;
    for (int b0 = 0; b0 < block_rows; b0 += kTileKV) {
        const int n_tile = min(kTileKV, B - b0);
        if (tid < 64) {
            for (int v_idx = tid; v_idx < n_tile * 16; v_idx += 64) {
                const int ti = v_idx >> 4;
                const int c  = v_idx & 15;
                reinterpret_cast<uint4*>(s_k[ti])[c] =
                    reinterpret_cast<const uint4*>(blk_k + (static_cast<size_t>(b0 + ti) * n_kv + kvh) * hd)[c];
            }
        } else {
            for (int v_idx = tid - 64; v_idx < n_tile * 16; v_idx += 64) {
                const int ti = v_idx >> 4;
                const int c  = v_idx & 15;
                reinterpret_cast<uint4*>(s_v[ti])[c] =
                    reinterpret_cast<const uint4*>(blk_v + (static_cast<size_t>(b0 + ti) * n_kv + kvh) * hd)[c];
            }
        }
        __syncthreads();

        for (int ti = 0; ti < n_tile; ++ti) {
            if (causal_block && b0 + ti > row) continue;
            const uint2 k_raw = *reinterpret_cast<const uint2*>(s_k[ti] + vec_off);
            const uint2 v_raw = *reinterpret_cast<const uint2*>(s_v[ti] + vec_off);
            const __half* k_h = reinterpret_cast<const __half*>(&k_raw);
            const __half* v_h = reinterpret_cast<const __half*>(&v_raw);
            float qk = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) qk = fmaf(q_reg[i], __half2float(k_h[i]), qk);
            const float score = wave32_sum(qk);
            const float m_new = fmaxf(m, score);
            const float alpha = __expf(m - m_new);
            const float p     = __expf(score - m_new);
            l = l * alpha + p;
            m = m_new;
            #pragma unroll
            for (int i = 0; i < 4; ++i) o_reg[i] = fmaf(p, __half2float(v_h[i]), o_reg[i] * alpha);
        }
        __syncthreads();
    }

    if (split_context) {
        float* dst = partial + ((size_t(row) * n_head + qh) * kDFlash2AttentionSplits + split)
                               * kDFlash2AttentionPartial;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst[vec_off + i] = o_reg[i];
        if (lane == 0) {
            dst[128] = m;
            dst[129] = l;
        }
        return;
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* out_ptr = out_f32 + (static_cast<size_t>(row) * n_head + qh) * hd + vec_off;
    #pragma unroll
    for (int i = 0; i < 4; ++i) out_ptr[i] = o_reg[i] * inv_l;
}

__global__ void dflash2_attn_merge_kernel(const float* partial, float* out,
                                           const int32_t* cache_len, int packed_ring) {
    if (!packed_ring && *cache_len < kDFlash2SplitMinContext) return;
    const float* src = partial + size_t(blockIdx.x) * kDFlash2AttentionSplits * kDFlash2AttentionPartial;
    float max_score = -1e30f;
    for (int split = 0; split < kDFlash2AttentionSplits; ++split)
        max_score = fmaxf(max_score, src[split * kDFlash2AttentionPartial + 128]);

    float numerator = 0.0f, denominator = 0.0f;
    for (int split = 0; split < kDFlash2AttentionSplits; ++split) {
        const float* shard = src + split * kDFlash2AttentionPartial;
        const float scale = __expf(shard[128] - max_score);
        numerator = fmaf(shard[threadIdx.x], scale, numerator);
        denominator = fmaf(shard[129], scale, denominator);
    }
    out[size_t(blockIdx.x) * 128 + threadIdx.x] = numerator / denominator;
}

// Stage 1 of Top-16: Grid (32 shards, k rows), Block (256 threads)
// Supports optional row_to_tok (cjk64k gathered vocab -> full token ID) and ban_mask/ban_penalty!
__global__ void dflash2_top16_shard_kernel(
    const float* __restrict__ logits,
    uint32_t* __restrict__ part_ids,
    float* __restrict__ part_vals,
    int k, int vocab,
    const uint32_t* __restrict__ row_to_tok,
    const uint8_t* __restrict__ ban_mask,
    float ban_penalty) {
    constexpr int kShards = 32;
    const int shard = blockIdx.x;
    const int row   = blockIdx.y;
    const int tid   = threadIdx.x;
    const int wave  = tid >> 5;
    const int lane  = tid & 31;
    if (row >= k) return;

    const int chunk = (vocab + kShards - 1) / kShards;
    const int beg = shard * chunk;
    const int end = min(vocab, beg + chunk);
    const float* lrow = logits + static_cast<size_t>(row) * vocab;

    __shared__ float    s_v[256];
    __shared__ uint32_t s_i[256];
    __shared__ float    s_wv[8];
    __shared__ uint32_t s_wi[8];

    float lv[4]    = {-1e30f, -1e30f, -1e30f, -1e30f};
    uint32_t li[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};

    for (int c = beg + tid; c < end; c += 256) {
        uint32_t id = row_to_tok ? row_to_tok[c] : static_cast<uint32_t>(c);
        float v = lrow[c];
        if (ban_mask && ban_mask[id]) v += ban_penalty;
        if (v > lv[3] || (v == lv[3] && id < li[3])) {
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (v > lv[r] || (v == lv[r] && id < li[r])) {
                    float pv = lv[r]; uint32_t pi = li[r];
                    lv[r] = v; li[r] = id;
                    v = pv; id = pi;
                }
            }
        }
    }

    int cur_ptr = 0;
    const size_t out_off = (static_cast<size_t>(row) * kShards + shard) * 16;
    for (int rank = 0; rank < 16; ++rank) {
        float cv = (cur_ptr < 4) ? lv[cur_ptr] : -1e30f;
        uint32_t ci = (cur_ptr < 4) ? li[cur_ptr] : 0xFFFFFFFFu;
        float wmax = wave32_max(cv);
        uint32_t wid = wave32_min_u32((cv == wmax) ? ci : 0xFFFFFFFFu);
        if (lane == 0) { s_wv[wave] = wmax; s_wi[wave] = wid; }
        __syncthreads();
        if (wave == 0) {
            float bv = (lane < 8) ? s_wv[lane] : -1e30f;
            uint32_t bi = (lane < 8) ? s_wi[lane] : 0xFFFFFFFFu;
            float bmax = wave32_max(bv);
            uint32_t bid = wave32_min_u32((bv == bmax) ? bi : 0xFFFFFFFFu);
            if (lane == 0) {
                s_v[0] = bmax;
                s_i[0] = bid;
                part_vals[out_off + rank] = bmax;
                part_ids[out_off + rank]  = bid;
            }
        }
        __syncthreads();
        if (ci == s_i[0] && cur_ptr < 4) ++cur_ptr;
    }
}

// Stage 2: Merge 32 shards -> Top-16 per row AND compute Rank-256 bilinear edge table [k, 16, 16]!
// Grid: (k), Block: (256 threads = 8 waves)
__global__ void dflash2_select_edges_kernel(
    const uint32_t* __restrict__ part_ids,
    const float* __restrict__ part_vals,
    const float* __restrict__ sel_hidden,
    const uint16_t* __restrict__ pred_cb,
    const uint16_t* __restrict__ succ_cb,
    uint32_t* __restrict__ out_cands,
    float* __restrict__ out_unary,
    float* __restrict__ out_edges,
    int k, int vocab, const uint32_t* __restrict__ anchor_id_ptr) {
    constexpr int kShards = 32;
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    if (row >= k) return;

    __shared__ uint32_t s_succ[16];
    __shared__ uint32_t s_pred[16];

    // Wave 0 merges `row` shards (32 lanes = 32 shards, each lane walks its 16 sorted entries!)
    // Wave 1 merges `row - 1` shards (or sets anchor_id if row == 0)
    auto merge_row = [&](int target_row, uint32_t* dst_ids, float* dst_vals) {
        const size_t base = (static_cast<size_t>(target_row) * kShards + lane) * 16;
        int ptr = 0;
        float cv = part_vals[base];
        uint32_t ci = part_ids[base];
        for (int rank = 0; rank < 16; ++rank) {
            float bmax = wave32_max(cv);
            uint32_t bid = wave32_min_u32((cv == bmax) ? ci : 0xFFFFFFFFu);
            if (lane == 0) {
                dst_ids[rank] = bid;
                if (dst_vals) dst_vals[rank] = bmax;
            }
            if (ci == bid) {
                ++ptr;
                if (ptr < 16) {
                    cv = part_vals[base + ptr];
                    ci = part_ids[base + ptr];
                } else {
                    cv = -1e30f;
                    ci = 0xFFFFFFFFu;
                }
            }
        }
    };

    if (wave == 0) {
        merge_row(row, s_succ, out_unary + row * 16);
        if (lane < 16) out_cands[row * 16 + lane] = s_succ[lane];
    } else if (wave == 1) {
        if (row == 0) {
            if (lane < 16) s_pred[lane] = *anchor_id_ptr;
        } else {
            merge_row(row - 1, s_pred, nullptr);
        }
    }
    __syncthreads();

    // Compute edge scores: 8 waves cover pred_idx in [0 .. (row==0 ? 1 : 16)) x succ_idx in [0..15]
    const int n_pred = (row == 0) ? 1 : 16;
    const float* h_row = sel_hidden + static_cast<size_t>(row) * 256;
    float* edge_tbl = out_edges + static_cast<size_t>(row) * 256;

    // Load h_row[lane + i*32] into registers (8 floats/lane)
    float hr[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) hr[i] = h_row[lane + i * 32];

    for (int pidx = wave; pidx < n_pred; pidx += 8) {
        const uint32_t ptok = min(s_pred[pidx], static_cast<uint32_t>(vocab - 1));
        const uint16_t* pcb = pred_cb + static_cast<size_t>(ptok) * 256;
        float ctx[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) ctx[i] = bf16_to_f32(pcb[lane + i * 32]) * hr[i];

        for (int j = 0; j < 16; ++j) {
            const uint32_t stok = min(s_succ[j], static_cast<uint32_t>(vocab - 1));
            const uint16_t* scb = succ_cb + static_cast<size_t>(stok) * 256;
            float sc = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) sc = fmaf(ctx[i], bf16_to_f32(scb[lane + i * 32]), sc);
            sc = wave32_sum(sc);
            if (lane == 0) edge_tbl[pidx * 16 + j] = sc;
        }
    }
}

__global__ void gather_uka_q8_rows_kernel(
    const int8_t* __restrict__ src_qs,
    const uint16_t* __restrict__ src_sc,
    int8_t* __restrict__ dst_qs,
    uint16_t* __restrict__ dst_sc,
    const uint32_t* __restrict__ row_to_tok,
    int dst_N, int K) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    if (r >= dst_N) return;
    const uint32_t src_r = row_to_tok[r];
    const int nb = K >> 5;
    const int k_u4 = K >> 4;
    const uint4* sq = reinterpret_cast<const uint4*>(src_qs + static_cast<size_t>(src_r) * K);
    uint4*       dq = reinterpret_cast<uint4*>(dst_qs + static_cast<size_t>(r) * K);
    for (int i = tid; i < k_u4; i += 256) dq[i] = sq[i];
    const uint16_t* ss = src_sc + static_cast<size_t>(src_r) * nb;
    uint16_t*       ds = dst_sc + static_cast<size_t>(r) * nb;
    for (int i = tid; i < nb; i += 256) ds[i] = ss[i];
}

} // namespace

void launch_gather_uka_q8_rows(
    const void* src_uka_q8, int src_N,
    void* dst_uka_q8, int dst_N,
    const uint32_t* row_to_tok, int K, hipStream_t stream) {
    const int8_t* sq = static_cast<const int8_t*>(src_uka_q8);
    const uint16_t* ss = reinterpret_cast<const uint16_t*>(sq + static_cast<size_t>(src_N) * K);
    int8_t* dq = static_cast<int8_t*>(dst_uka_q8);
    uint16_t* ds = reinterpret_cast<uint16_t*>(dq + static_cast<size_t>(dst_N) * K);
    hipLaunchKernelGGL(gather_uka_q8_rows_kernel, dim3(dst_N), dim3(256), 0, stream,
                       sq, ss, dq, ds, row_to_tok, dst_N, K);
}

void launch_embed_q5_k_batch(
    const void* token_embd_q5_k, const int32_t* token_ids,
    float* out_TH, int T, int H, hipStream_t stream) {
    hipLaunchKernelGGL(embed_q5_k_batch_kernel, dim3((H + 255) / 256, T), dim3(256), 0, stream,
                       static_cast<const BlockQ5_K*>(token_embd_q5_k), token_ids, out_TH, T, H);
}

void launch_dflash2_stream_mean(const float* R_hc, float* captured, int rows, int H, int slot_idx, int n_slots, hipStream_t stream) {
    const int total = rows * (H >> 2);
    hipLaunchKernelGGL(dflash2_stream_mean_kernel, dim3((total + 255) / 256), dim3(256), 0, stream,
                       R_hc, captured, rows, H, slot_idx, n_slots);
}

void launch_dflash2_context_kv_write(
    const float* k_in, const float* v_in, const float* k_norm,
    __half* ring_k, __half* ring_v,
    int rows, int start_pos, int n_kv, int hd, int window, float rope_theta, float eps, hipStream_t stream,
    int rope_start_pos, int row_stride) {
    if (row_stride <= 0) row_stride = n_kv * hd;
    hipLaunchKernelGGL(dflash2_context_kv_write_kernel, dim3(n_kv, rows), dim3(32), 0, stream,
                       k_in, v_in, k_norm, ring_k, ring_v, rows, start_pos, n_kv, hd, window, rope_theta, eps,
                       rope_start_pos, row_stride);
}

void launch_dflash2_store_projected_kv(
    const float* k_in, const float* v_in, float* interleaved_out,
    int rows, int width, hipStream_t stream) {
    const int total = rows * (width >> 2);
    hipLaunchKernelGGL(dflash2_store_projected_kv_kernel, dim3((total + 255) / 256), dim3(256), 0, stream,
                       k_in, v_in, interleaved_out, rows, width);
}

void launch_dflash2_conv_pre(const float* input, const float* dynamic, const float* base, float* output, int B, int H, hipStream_t stream) {
    const int total = B * (H >> 2);
    hipLaunchKernelGGL(dflash2_conv_pre_kernel, dim3((total + 255) / 256), dim3(256), 0, stream,
                       input, dynamic, base, output, B, H);
}

void launch_dflash2_conv_post_rms(
    const float* proj, const float* dynamic, const float* base, const float* residual,
    const float* norm_w, float* res_out, float* norm_out, int B, int H, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(dflash2_conv_post_rms_kernel, dim3(B), dim3(256), 0, stream,
                       proj, dynamic, base, residual, norm_w, res_out, norm_out, B, H, eps);
}

void launch_dflash2_qkv_prepare(
    const float* q_in, const float* k_in, const float* v_in,
    const float* q_norm, const float* k_norm,
    __half* q_out, __half* k_blk, __half* v_blk,
    int B, const int32_t* base_pos_ptr, int n_head, int n_kv, int hd, float rope_theta, float eps, hipStream_t stream) {
    hipLaunchKernelGGL(dflash2_qkv_prepare_kernel, dim3(n_head + n_kv, B), dim3(32), 0, stream,
                       q_in, k_in, v_in, q_norm, k_norm, q_out, k_blk, v_blk, B, base_pos_ptr, n_head, n_kv, hd, rope_theta, eps);
}

void launch_dflash2_attn(
    const __half* q_fp16, const __half* ring_k, const __half* ring_v,
    const __half* blk_k, const __half* blk_v, float* out_f32,
    int B, const int32_t* cache_len_ptr, int n_head, int n_kv, int hd, int window,
    bool causal_block, hipStream_t stream, float* split_scratch, bool packed_ring) {
    const int gqa = n_head / n_kv;
    const int packed = packed_ring ? 1 : 0;
    if (split_scratch) {
        hipLaunchKernelGGL(dflash2_attn_kernel<true>, dim3(n_kv, B, gqa / 4 * kDFlash2AttentionSplits),
                           dim3(128), 0, stream, q_fp16, ring_k, ring_v, blk_k, blk_v, out_f32,
                           B, cache_len_ptr, n_head, n_kv, hd, window, causal_block, split_scratch, packed);
        hipLaunchKernelGGL(dflash2_attn_merge_kernel, dim3(B * n_head), dim3(128), 0, stream,
                           split_scratch, out_f32, cache_len_ptr, packed);
    } else {
        hipLaunchKernelGGL(dflash2_attn_kernel<false>, dim3(n_kv, B, gqa / 4), dim3(128), 0, stream,
                           q_fp16, ring_k, ring_v, blk_k, blk_v, out_f32, B, cache_len_ptr,
                           n_head, n_kv, hd, window, causal_block, nullptr, packed);
    }
}

// One wave quantizes 32 activations, matching the checkpoint weight blocks.
__global__ void dflash2_head_quant_kernel(const float* input, int8_t* quant, float* scales,
                                          int groups) {
    const int group = blockIdx.x * 8 + threadIdx.x / 32;
    if (group >= groups) return;
    const int lane = threadIdx.x % 32;
    const int index = group * 32 + lane;
    const float value = input[index];
    const float peak = wave32_max(fabsf(value));
    const float scale = peak / 127.0f;
    const float inv = peak > 0.0f ? 127.0f / peak : 0.0f;
    quant[index] = static_cast<int8_t>(fminf(127.0f, fmaxf(-127.0f, nearbyintf(value * inv))));
    if (lane == 0) scales[group] = scale;
}

// Persistent UKA_Q8 GEMV/GEMM using hardware signed-dot4. Each block stages
// the small quantized activation tile in LDS once, then every wave revisits it
// for as many output rows as needed. Weight rows are consumed as contiguous
// 16-byte vectors, so the large weight tensor dominates DRAM traffic.
template<int Rows>
__global__ void dflash2_q8_gemm_kernel(const uint4* __restrict__ weights,
                                       const __half* __restrict__ weight_scales,
                                       const int4* __restrict__ input,
                                       const float* __restrict__ input_scales,
                                       float* __restrict__ output,
                                       int N, int K, int scales_in_shared) {
    extern __shared__ int4 shared_input[];
    const int vec_count = K >> 4;
    const int word_count = K >> 2;
    const int group_count = K >> 5;
    int32_t* sx = reinterpret_cast<int32_t*>(shared_input);
    float* ss = reinterpret_cast<float*>(sx + Rows * word_count);
    const int tid = threadIdx.x;
    const int block_threads = static_cast<int>(blockDim.x);
    for (int i = tid; i < Rows * vec_count; i += block_threads) shared_input[i] = input[i];
    if (scales_in_shared) {
        for (int i = tid; i < Rows * group_count; i += block_threads) ss[i] = input_scales[i];
    }
    __syncthreads();

    constexpr int kWavesPerBlock = 8;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int wave_stride = gridDim.x * kWavesPerBlock;
    for (int out_row = blockIdx.x * kWavesPerBlock + wave; out_row < N; out_row += wave_stride) {
        const uint4* wrow = weights + static_cast<size_t>(out_row) * vec_count;
        const __half* wsrow = weight_scales + static_cast<size_t>(out_row) * group_count;
        float sums[Rows] = {};
        for (int vec = lane; vec < vec_count; vec += 32) {
            const uint4 raw = UKA_RDNA4_WEIGHT_LOAD(wrow + vec);
            const int group = vec >> 1;
            const float sw = __half2float(wsrow[group]);
            #pragma unroll
            for (int row = 0; row < Rows; ++row) {
                const int32_t* x = sx + row * word_count + vec * 4;
                int32_t dot = 0;
                dot = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(raw.x), true, x[0], dot, false);
                dot = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(raw.y), true, x[1], dot, false);
                dot = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(raw.z), true, x[2], dot, false);
                dot = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(raw.w), true, x[3], dot, false);
                const float x_scale = scales_in_shared ? ss[row * group_count + group]
                                                       : input_scales[row * group_count + group];
                sums[row] = fmaf(static_cast<float>(dot), sw * x_scale, sums[row]);
            }
        }
        #pragma unroll
        for (int row = 0; row < Rows; ++row) {
            const float sum = wave32_sum(sums[row]);
            if (lane == 0) output[static_cast<size_t>(row) * N + out_row] = sum;
        }
    }
}

void launch_dflash2_q8_quantize(const float* input, int8_t* quant, float* scales,
                                int rows, int width, hipStream_t stream) {
    const int groups = rows * width / 32;
    hipLaunchKernelGGL(dflash2_head_quant_kernel, dim3((groups + 7) / 8), dim3(256), 0, stream,
                       input, quant, scales, groups);
}

template<int Rows>
static void launch_dflash2_q8_gemm_rows(const void* weights, const int8_t* input,
                                        const float* input_scales, float* output,
                                        int N, int K, hipStream_t stream) {
    const auto* wq = static_cast<const int8_t*>(weights);
    const auto* w4 = reinterpret_cast<const uint4*>(wq);
    const auto* ws = reinterpret_cast<const __half*>(wq + static_cast<size_t>(N) * K);
    const auto* x4 = reinterpret_cast<const int4*>(input);
    constexpr int kWavesPerBlock = 8;
    const int row_blocks = (N + kWavesPerBlock - 1) / kWavesPerBlock;
    const int persistent_cap = N >= 65536 ? 256 : (K >= 4096 ? 64 : 192);
    const int blocks = row_blocks < persistent_cap ? row_blocks : persistent_cap;
    const int groups = K / 32;
    const size_t input_bytes = static_cast<size_t>(Rows) * K;
    const size_t scale_bytes = static_cast<size_t>(Rows) * groups * sizeof(float);
    const bool scales_in_shared = input_bytes + scale_bytes <= size_t(64) * 1024;
    const size_t shared_bytes = input_bytes + (scales_in_shared ? scale_bytes : 0);
    hipLaunchKernelGGL(dflash2_q8_gemm_kernel<Rows>, dim3(blocks), dim3(256), shared_bytes, stream,
                       w4, ws, x4, input_scales, output, N, K, scales_in_shared ? 1 : 0);
}

void launch_dflash2_q8_gemm(const void* weights, const int8_t* input, const float* input_scales,
                            float* output, int rows, int N, int K, hipStream_t stream) {
    switch (rows) {
        case 1: return launch_dflash2_q8_gemm_rows<1>(weights, input, input_scales, output, N, K, stream);
        case 2: return launch_dflash2_q8_gemm_rows<2>(weights, input, input_scales, output, N, K, stream);
        case 3: return launch_dflash2_q8_gemm_rows<3>(weights, input, input_scales, output, N, K, stream);
        case 4: return launch_dflash2_q8_gemm_rows<4>(weights, input, input_scales, output, N, K, stream);
        case 5: return launch_dflash2_q8_gemm_rows<5>(weights, input, input_scales, output, N, K, stream);
        case 6: return launch_dflash2_q8_gemm_rows<6>(weights, input, input_scales, output, N, K, stream);
        case 7: return launch_dflash2_q8_gemm_rows<7>(weights, input, input_scales, output, N, K, stream);
        case 8: return launch_dflash2_q8_gemm_rows<8>(weights, input, input_scales, output, N, K, stream);
    }
}

void launch_dflash2_q8_head(const void* weights, const float* input, float* logits,
                            int8_t* q_input, float* q_scales, int rows, int vocab, int hidden,
                            hipStream_t stream) {
    launch_dflash2_q8_quantize(input, q_input, q_scales, rows, hidden, stream);
    launch_dflash2_q8_gemm(weights, q_input, q_scales, logits, rows, vocab, hidden, stream);
}

void launch_dflash2_select(
    const float* logits, const float* sel_hidden,
    const uint16_t* pred_cb_bf16, const uint16_t* succ_cb_bf16,
    uint32_t* part_ids, float* part_vals,
    uint32_t* out_cands, float* out_unary, float* out_edges,
    int k, int active_vocab, int full_vocab, const uint32_t* anchor_id_ptr,
    const uint32_t* row_to_tok, const uint8_t* ban_mask, float ban_penalty, hipStream_t stream) {
    hipLaunchKernelGGL(dflash2_top16_shard_kernel, dim3(32, k), dim3(256), 0, stream,
                       logits, part_ids, part_vals, k, active_vocab, row_to_tok, ban_mask, ban_penalty);
    hipLaunchKernelGGL(dflash2_select_edges_kernel, dim3(k), dim3(256), 0, stream,
                       part_ids, part_vals, sel_hidden, pred_cb_bf16, succ_cb_bf16,
                       out_cands, out_unary, out_edges, k, full_vocab, anchor_id_ptr);
}

// Per-row logsumexp of (logit + ban_penalty * ban_mask) — the normalizer for
// true top-M marginal probabilities (DForkTree speculative drafting).
// One 256-thread block per row; online max+sum stream, wave+shared merge.
constexpr int kLseShards = 32;

template<bool Sharded>
__global__ void dflash2_lse_kernel(
    const float* __restrict__ logits,     // [k, vocab]
    float* __restrict__ out_lse,          // [k]
    int k, int vocab,
    const uint8_t* __restrict__ ban_mask,
    float ban_penalty) {
    const int row = blockIdx.x;
    if (row >= k) return;
    const float* lrow = logits + static_cast<size_t>(row) * vocab;
    const int tid   = threadIdx.x;
    const int wave  = tid >> 5;
    const int lane  = tid & 31;

    float m = -1e30f, s = 0.0f;
    const int begin = Sharded ? int(blockIdx.y) * vocab / kLseShards : 0;
    const int end = Sharded ? (int(blockIdx.y) + 1) * vocab / kLseShards : vocab;
    for (int i = begin + tid; i < end; i += 256) {
        float v = lrow[i];
        if (ban_mask && ban_mask[i]) v += ban_penalty;
        const float mn = fmaxf(m, v);
        s = s * __expf(m - mn) + __expf(v - mn);
        m = mn;
    }
    // Merge (max, sum) pairs within the wave.
    for (int off = 16; off; off >>= 1) {
        const float mo = __shfl_xor(m, off, 32);
        const float so = __shfl_xor(s, off, 32);
        const float mn = fmaxf(m, mo);
        s = s * __expf(m - mn) + so * __expf(mo - mn);
        m = mn;
    }
    __shared__ float s_m[8], s_s[8];
    if (lane == 0) { s_m[wave] = m; s_s[wave] = s; }
    __syncthreads();
    if (tid < 32) {
        float m2 = (lane < 8) ? s_m[lane] : -1e30f;
        float s2 = (lane < 8) ? s_s[lane] : 0.0f;
        for (int off = 4; off; off >>= 1) {
            const float mo = __shfl_xor(m2, off, 32);
            const float so = __shfl_xor(s2, off, 32);
            const float mn = fmaxf(m2, mo);
            s2 = s2 * __expf(m2 - mn) + so * __expf(mo - mn);
            m2 = mn;
        }
        if (lane == 0) {
            if constexpr (Sharded) {
                const size_t index = (size_t(row) * kLseShards + blockIdx.y) * 2;
                out_lse[index] = m2;
                out_lse[index + 1] = s2;
            } else {
                out_lse[row] = m2 + __logf(s2);
            }
        }
    }
}

__global__ void dflash2_lse_merge_kernel(const float* partial, float* out) {
    const size_t i = (size_t(blockIdx.x) * kLseShards + threadIdx.x) * 2;
    const float m = partial[i];
    float largest = m;
    for (int off = 16; off; off >>= 1)
        largest = fmaxf(largest, __shfl_xor(largest, off, 32));
    const float total = wave32_sum(partial[i + 1] * __expf(m - largest));
    if (threadIdx.x == 0) out[blockIdx.x] = largest + __logf(total);
}

void launch_dflash2_lse(
    const float* logits, float* out_lse, int k, int vocab,
    const uint8_t* ban_mask, float ban_penalty, hipStream_t stream, float* shard_scratch) {
    if (shard_scratch) {
        hipLaunchKernelGGL(dflash2_lse_kernel<true>, dim3(k, kLseShards), dim3(256), 0, stream,
                           logits, shard_scratch, k, vocab, ban_mask, ban_penalty);
        hipLaunchKernelGGL(dflash2_lse_merge_kernel, dim3(k), dim3(kLseShards), 0, stream,
                           shard_scratch, out_lse);
    } else {
        hipLaunchKernelGGL(dflash2_lse_kernel<false>, dim3(k), dim3(256), 0, stream,
                           logits, out_lse, k, vocab, ban_mask, ban_penalty);
    }
}

// Gather `n` rows of a row-major float table by index — used to compact the
// accepted tree path's captured hidden states before commit_context.
__global__ void dflash2_gather_kernel(
    const float* __restrict__ src, const int32_t* __restrict__ idx,
    int n, int row_elems, float* __restrict__ dst) {
    const int r = blockIdx.x;
    if (r >= n) return;
    const float* in  = src + static_cast<size_t>(idx[r]) * row_elems;
    float*       out = dst + static_cast<size_t>(r) * row_elems;
    for (int i = threadIdx.x; i < row_elems; i += blockDim.x) out[i] = in[i];
}

void launch_dflash2_gather(
    const float* src, const int32_t* idx, int n, int row_elems,
    float* dst, hipStream_t stream) {
    if (n > 0)
        hipLaunchKernelGGL(dflash2_gather_kernel, dim3(n), dim3(256), 0, stream,
                           src, idx, n, row_elems, dst);
}

} // namespace uka::kernels
