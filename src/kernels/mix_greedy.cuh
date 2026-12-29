#pragma once

// Exact greedy and top-k indices for an unrotated, 2048-column MIX1 i8 G4 head.
// The full, unchanged codes are used for every possible winning row.
// Included after the wave and BF16 helpers in mix_wave32.hip.

__device__ __forceinline__ int greedy_key(float x) {
    unsigned u = __float_as_uint(x);
    return int((u >> 31) ? (u ^ 0x7fffffff) : u);
}

// The high three bits of each biased code select a midpoint 32*h - 112.5.
// For a scale s, every residual has magnitude between 0.5*|s| and 15.5*|s|.
// Both full and midpoint coefficient norms are therefore <= 256*||residual||.
// The exact and screening sums each have fewer than 128 FP32 roundings on any
// path. 2*256*gamma(128) < 0.004 with unit roundoff 2^-24. The factor 1.012
// also covers both rounded norms and the final addition. Reject extreme
// exponents, pad the input norm and add an absolute guard for tiny products.
// A failed range check anywhere makes every wave use the original dot.
extern "C" __global__ __launch_bounds__(threads) void mix_head_pack(const uint4* q, const uint16_t* s,
                                                                    uint32_t* dst, float* rad, GreedyState* st,
                                                                    unsigned rows) {
    constexpr unsigned B = 3;
    const unsigned row = wave_index();
    if (row >= rows) return;
    float sq = 0;
    uint32_t p[2 * B]{};
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        auto v = q[(row * 4 + i) * wave + lane_id()];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int u = 4 * i + j;
            float a = bf16(s[row * 16 + u]);
            if (!(a == 0 || (fabsf(a) >= 0x1p-35f && fabsf(a) <= 0x1p32f))) atomicExch(&st->invalid, 1);
            constexpr unsigned mask = (1 << (8 - B)) - 1;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                unsigned byte = (v[j] >> (8 * k)) & 255;
                unsigned hi = (byte ^ 128) >> (8 - B);
                unsigned off = B * (u * 4 + k);
                p[off / 32] |= hi << (off % 32);
                if (off % 32 > 32 - B) p[off / 32 + 1] |= hi >> (32 - off % 32);
                float r = (float(byte & mask) - float(mask) * .5f) * a;
                sq = fmaf(r, r, sq);
            }
        }
    }
    uint32_t* out = dst + row * wave * 2 * B;
    uint4 u{p[0], p[1], p[2], p[3]};
    reinterpret_cast<uint4*>(out)[lane_id()] = u;
    reinterpret_cast<uint2*>(out + wave * 4)[lane_id()] = {p[4], p[5]};
    float r = sum_wave(sq);
    if (!lane_id()) rad[row] = sqrtf(r) * 1.012f;
}

__device__ __forceinline__ void greedy_start(const float4* x, GreedyState* st) {
    if (threadIdx.x >= 32) return;
    float sum = 0;
    #pragma unroll
    for (unsigned g = 0; g < 16; g++) {
        auto v = x[g * 32 + threadIdx.x];
        #pragma unroll
        for (unsigned j = 0; j < 4; j++)
            sum = fmaf(v[j], v[j], sum);
    }
    sum = sum_wave(sum);
    if (threadIdx.x == 0) {
        st->norm = !st->invalid && sum < 0x1p100f ? sqrtf(sum + 1.e-22f) : INFINITY;
        st->lower = greedy_key(-INFINITY);
    }
}

extern "C" __global__ __launch_bounds__(threads) void mix_head_start(const float4* x, GreedyState* st) {
    greedy_start(x, st);
}

extern "C" __global__ __launch_bounds__(threads) void mix_head_top_start(const float4* x, TopState* st) {
    st->witness[threadIdx.x] = greedy_key(-INFINITY);
    st->witness[threadIdx.x + threads] = greedy_key(-INFINITY);
    greedy_start(x, &st->base);
}

extern "C" __global__ __launch_bounds__(threads) void mix_head_score(const uint32_t* q, const uint16_t* s,
                                                                     const float4* x, float* y, unsigned rows) {
    constexpr unsigned B = 3;
    const unsigned row = wave_index();
    if (row >= rows) return;
    auto w = q + row * wave * 2 * B;
    auto a = reinterpret_cast<const uint4*>(w)[lane_id()];
    uint32_t p[2 * B]{a.x, a.y, a.z, a.w};
    auto b = reinterpret_cast<const uint2*>(w + wave * 4)[lane_id()];
    p[4] = b.x;
    p[5] = b.y;
    float acc[4]{};
    #pragma unroll
    for (unsigned g = 0; g < 16; g++) {
        float4 v = x[g * wave + lane_id()];
        float tmp = 0;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            unsigned off = B * (g * 4 + k);
            unsigned z = p[off / 32] >> (off % 32);
            if (off % 32 > 32 - B) z |= p[off / 32 + 1] << (32 - off % 32);
            float c = float(z & 7) * 32.0f - 112.5f;
            tmp = fmaf(c, v[k], tmp);
        }
        acc[g % 4] = fmaf(tmp, bf16(s[row * 16 + g]), acc[g % 4]);
    }
    float out = sum_wave((acc[0] + acc[1]) + (acc[2] + acc[3]));
    if (!lane_id()) y[row] = out;
}

__device__ __forceinline__ float greedy_dot(const uint4* q, const uint16_t* s, const float4* x, unsigned row) {
    float acc = 0;
    #pragma unroll
    for (unsigned g = 0; g < 16; g += 4) {
        uint4 v = q[(row * 4 + g / 4) * wave + lane_id()];
        #pragma unroll
        for (unsigned u = 0; u < 4; u++) {
            auto a = x[(g + u) * wave + lane_id()];
            float scale = bf16(s[row * 16 + g + u]);
            #pragma unroll
            for (unsigned j = 0; j < 4; j++)
                acc = fmaf(int8_t(v[u] >> (8 * j)) * scale, a[j], acc);
        }
    }
    return sum_wave(acc);
}

// A poor estimate affects work only. Each seed contributes an original,
// eligible logit, so their maximum is a lower bound on the winning score.
__device__ __forceinline__ float greedy_seed(const uint4* q, const uint16_t* s,
                                              const float4* x, const float* y) {
    // Only full chunks are seeded. The tail is still scored and refined.
    unsigned row = wave_index() * 128 + lane_id();
    unsigned pick = row;
    float best = y[pick];
    #pragma unroll
    for (unsigned i = 1; i < 4; i++) {
        float v = y[row + i * wave];
        if (v > best) {
            pick = row + i * wave;
            best = v;
        }
    }
    #pragma unroll
    for (unsigned d = 16; d; d /= 2) {
        float v = __shfl_down(best, d);
        unsigned k = __shfl_down(pick, d);
        if (v > best) {
            best = v;
            pick = k;
        }
    }
    pick = __shfl(pick, 0);
    return greedy_dot(q, s, x, pick);
}

extern "C" __global__ __launch_bounds__(threads) void mix_head_seed(const uint4* q, const uint16_t* s,
                                                                    const float4* x, const float* y,
                                                                    GreedyState* st) {
    float val = greedy_seed(q, s, x, y);
    if (!lane_id() && isfinite(val) && isfinite(st->norm)) atomicMax(&st->lower, greedy_key(val));
}

// The Cauchy-Schwarz upper bound must lose strictly. Keep every tie and
// feed the same argmax implementation as an unscreened projection.
extern "C" __global__ __launch_bounds__(threads) void mix_head_refine(const uint4* q, const uint16_t* s,
                                                                      const float4* x, float* y,
                                                                      const float* rad, const GreedyState* st,
                                                                      unsigned rows) {
    const unsigned row = wave_index();
    if (row >= rows) return;
    bool keep = false;
    if (!lane_id()) {
        float upper = y[row] + (rad[row] * st->norm + 1.e-9f);
        keep = !isfinite(upper) || greedy_key(upper) >= st->lower;
    }
    float out = __shfl(int(keep), 0) ? greedy_dot(q, s, x, row) : -INFINITY;
    if (!lane_id()) y[row] = out;
}

// Each 128-row window contributes at most one original logit to exactly
// one bin. Thus k bin maxima witness k distinct eligible rows even when
// they have the same score. Unknown or empty bins contribute -infinity.
extern "C" __global__ __launch_bounds__(threads) void mix_head_top_seed(
    const uint4* q, const uint16_t* s, const float4* x, const float* y, TopState* state) {
    float val = greedy_seed(q, s, x, y);
    if (!lane_id() && isfinite(val) && isfinite(state->base.norm))
        atomicMax(&state->witness[wave_index() & 255u], greedy_key(val));
}

extern "C" __global__ __launch_bounds__(threads) void mix_head_kth(TopState* state, unsigned k) {
    __shared__ int bins[256];
    const unsigned i = threadIdx.x;
    const int a = bins[i] = state->witness[i];
    const int b = bins[i + threads] = state->witness[i + threads];
    __syncthreads();
    unsigned ar = 1, br = 1;
    #pragma unroll 8
    for (unsigned j = 0; j < 256; ++j) {
        const int v = bins[j];
        ar += v > a || (v == a && j < i);
        br += v > b || (v == b && j < i + threads);
    }
    if (ar == k) state->base.lower = a;
    if (br == k) state->base.lower = b;
}

// Three magnitude bits and a sign bit. Each packed byte decodes to a
// half-integer after subtracting 127.5. For nonzero scales the minimum residual
// stays at 0.5 times the group scale, so the same norm proof applies.
// Use the same byte permutation for the radius and the screening dot.
__device__ __forceinline__ uint32_t top_centers(uint32_t z) {
    const uint32_t sign = ((z >> 3) & 0x01010101u) * 255u;
    // Positive centers: 5.5, 17.5, 29.5, 42.5, 56.5, 71.5, 89.5, 113.5.
    return __builtin_amdgcn_perm(0xf1d9c7b8u, 0xaa9d9185u, z & 0x07070707u) ^ sign;
}

extern "C" __global__ __launch_bounds__(threads)
void mix_head_top_pack(const uint4* q, const uint16_t* s, uint32_t* dst, float* rad,
                       GreedyState* st, unsigned rows) {
    const unsigned row = wave_index();
    if (row >= rows) return;
    float sq = 0;
    uint32_t p[8]{};
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        auto v = q[(row * 4 + i) * wave + lane_id()];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int g = 4 * i + j;
            float a = bf16(s[row * 16 + g]);
            if (!(a == 0 || (fabsf(a) >= 0x1p-35f && fabsf(a) <= 0x1p32f))) atomicExch(&st->invalid, 1);
            uint32_t codes = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int c = int8_t(v[j] >> (8 * k));
                const unsigned m = c < 0 ? -c : c;
                const unsigned bin = (m >= 12) + (m >= 24) + (m >= 36) + (m >= 50) +
                                     (m >= 64) + (m >= 80) + (m >= 100);
                codes |= (bin | ((c < 0) << 3)) << (8 * k);
            }
            p[g / 2] |= codes << (4 * (g & 1));
            const uint32_t centers = top_centers(codes);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int c = int8_t(v[j] >> (8 * k));
                const float center = float((centers >> (8 * k)) & 255) - 127.5f;
                const float r = (float(c) - center) * a;
                sq = fmaf(r, r, sq);
            }
        }
    }
    auto* out = reinterpret_cast<uint4*>(dst) + row * wave * 2 + lane_id();
    out[0] = {p[0], p[1], p[2], p[3]};
    out[wave] = {p[4], p[5], p[6], p[7]};
    const float r = sum_wave(sq);
    if (!lane_id()) rad[row] = sqrtf(r) * 1.012f;
}

extern "C" __global__ __launch_bounds__(threads)
void mix_head_top_score(const uint32_t* q, const uint16_t* s, const float4* x, float* y, unsigned rows) {
    const unsigned row = wave_index();
    if (row >= rows) return;
    auto* src = reinterpret_cast<const uint4*>(q) + row * wave * 2 + lane_id();
    const uint4 p[2]{src[0], src[wave]};
    float acc[4]{};
    #pragma unroll
    for (unsigned g = 0; g < 16; g++) {
        float4 v = x[g * wave + lane_id()];
        const uint32_t z = p[g / 8][(g / 2) & 3] >> ((g & 1) * 4);
        const uint32_t word = top_centers(z);
        float tmp = 0;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            const float c = float((word >> (8 * k)) & 255) - 127.5f;
            tmp = fmaf(c, v[k], tmp);
        }
        acc[g % 4] = fmaf(tmp, bf16(s[row * 16 + g]), acc[g % 4]);
    }
    float out = sum_wave((acc[0] + acc[1]) + (acc[2] + acc[3]));
    if (!lane_id()) y[row] = out;
}
