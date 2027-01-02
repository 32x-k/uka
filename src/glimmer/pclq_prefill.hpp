#pragma once
// Included inside the PCLQ translation unit. One projection is expanded at
// a time. Its signed bytes have the exact ordering checked by trace_action.
struct Batch {
    static constexpr int limit = 1024, width = 19968;
    Dev<signed char> w{width * 6656}, q{limit * width};
    Dev<float> h{limit * width}, sc{limit * (width / 64)};
    Dev<int> partial{8 * width * (6656 / 64)};
};

template <int B, bool Second>
__device__ __forceinline__ void rotate_row(const U *a, const float *x, float *tmp,
                                           signed char *q, float *sc, int k) {
    const int lane = threadIdx.x % 32;
    const int block = blockIdx.x * 4 + threadIdx.x / 32;
    if (block >= k / 128)
        return;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int j = block * 128 + lane + 32 * i;
        if constexpr (Second)
            v[i] = tmp[j % (k / 128) * 128 + j / (k / 128)] * sign_at<true>(a, j);
        else
            v[i] = float(_Float16(x[j])) * scale_at<true>(a, 18, j);
    }
    transform128<32>(v, lane);
    if constexpr (Second)
        write_quant<B, 32>(v, block, lane, q, sc);
    else {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            tmp[block * 128 + lane + 32 * i] = v[i];
    }
}

template <int B, bool Second>
__global__ void rotate_batch(const U *a, const float *x, float *tmp, signed char *q, float *sc,
                             int k) {
    const int row = blockIdx.y;
    rotate_row<B, Second>(a, x + row * k, tmp + row * k, q + row * k, sc + row * (k / B), k);
}

#include "pclq_rank.hpp"
#include "pclq_rotate.hpp"

// The two wave32 architectures distribute WMMA accumulator elements
// differently between the low and high halves of a wave.
__device__ __forceinline__ int token_lane(int side, int element) {
#if defined(__gfx1151__)
    return 2 * element + side;
#else
    return 8 * side + element;
#endif
}

// Use the idle verification buffer for a K-major view of 16-byte fragments.
// Neighboring tokens are now contiguous in a wave's WMMA operand. The
// original quantized rows remain available for sparse residual corrections.
__global__ void pack_fragments(const Quad *in, Quad *out, int rows, int chunks) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * chunks)
        out[(i % chunks) * rows + i / chunks] = in[i];
}

// A wave reuses a weight fragment across Groups 16-token tiles. For large
// MLP projections it also reuses each token fragment across two sets of
// 16 output channels. Every channel set belongs to the same scale tile.
template <int B, bool Audit = false, int Groups = 1, int Channels = 1>
__global__ void batch_dot(const U *__restrict__ a, const signed char *__restrict__ w,
                          const signed char *__restrict__ q, const float *__restrict__ sc,
                          float *__restrict__ out, int rows, int n, int k, int *partial,
                          const signed char *packed) {
    constexpr int span = 16384 / B;
    const int lane = threadIdx.x % 32, side = lane / 16;
    const int slab = Channels == 1 ? 0 : blockIdx.z * gridDim.x;
    const int r = (slab + blockIdx.x) * 64 + threadIdx.x / 32 * Channels * 16 + lane % 16;
    const int base = blockIdx.y * Groups * 16;
    const int nb = k / B;
#if defined(__gfx1201__)
    using Frag = int __attribute__((ext_vector_type(2)));
#else
    using Frag = int __attribute__((ext_vector_type(4)));
#endif
    using Acc = int __attribute__((ext_vector_type(8)));
    float sums[Groups][Channels][8] = {};
    for (int j = 0; j < nb; ++j) {
        const int tile = r / span * nb + j;
        const auto *weight = w + (tile * span + r % span) * B;
        Acc dot[Groups][Channels] = {};
#pragma unroll
        for (int u = 0; u < B; u += 16) {
            Frag x[Groups], y[Channels];
#if defined(__gfx1201__)
            const int offset = u + side * 8;
#else
            const int offset = u;
#endif
#pragma unroll
            for (int m = 0; m < Groups; ++m) {
                const int token = min(base + m * 16 + lane % 16, rows - 1);
                if constexpr (Channels == 2)
                    __builtin_memcpy(&x[m], packed + (j * B + u) * rows + token * 16 + (offset - u),
                                     sizeof(Frag));
                else
                    __builtin_memcpy(&x[m], q + token * k + j * B + offset, sizeof(Frag));
            }
#pragma unroll
            for (int c = 0; c < Channels; ++c)
                __builtin_memcpy(&y[c], weight + c * 16 * B + offset, sizeof(Frag));
#pragma unroll
            for (int m = 0; m < Groups; ++m)
#pragma unroll
                for (int c = 0; c < Channels; ++c) {
#if defined(__gfx1201__)
                    dot[m][c] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, x[m], true, y[c], dot[m][c], false);
#elif defined(__gfx1151__)
                    dot[m][c] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                        true, x[m], true, y[c], dot[m][c], false);
#endif
                }
        }
        float ws = asf(a[a[17] + tile]);
#pragma unroll
        for (int m = 0; m < Groups; ++m) {
            const int token = min(base + 16 * m + lane % 16, rows - 1);
            float scale = sc[token * nb + j];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int t = token_lane(side, i);
                float v = __shfl(scale, t, 32);
#pragma unroll
                for (int c = 0; c < Channels; ++c) {
                    if constexpr (Audit) {
                        int row = base + m * 16 + t;
                        if (row < rows)
                            partial[row * n * nb + tile * span + r % span + c * 16] = dot[m][c][i];
                    }
                    sums[m][c][i] += float(dot[m][c][i]) * ws * v;
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < Channels; ++c) {
        const int channel = r + c * 16;
        if (a[26]) {
            for (U u = a[a[21] + channel]; u < a[a[21] + channel + 1]; ++u) {
                const int col = a[a[22] + u];
                const float v = asf(a[a[23] + u]);
#pragma unroll
                for (int m = 0; m < Groups; ++m)
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        int t = min(base + 16 * m + token_lane(side, i), rows - 1);
                        sums[m][c][i] += v * float(q[t * k + col]) * sc[t * nb + col / B];
                    }
            }
        }
        const float factor = scale_at<true>(a, 19, channel);
#pragma unroll
        for (int m = 0; m < Groups; ++m)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                int t = base + 16 * m + token_lane(side, i);
                if (t < rows)
                    out[t * n + channel] = sums[m][c][i] * factor;
            }
    }
}

// Pack two K16 activation fragments together. Each half-wave consumes
// its own eight bytes of both fragments in one 16-byte load.
template <int Block>
__global__ void pair_tokens(const Quad *in, Quad *out, int rows, int k,
                            const float *sc, float *dst) {
    const int t = blockIdx.x * 16 + threadIdx.x % 16;
    const int chunk = blockIdx.y * 16 + threadIdx.x / 16;
    if (t >= rows)
        return;
    // Transpose the scales into the idle first-pass rotation buffer.
    constexpr int chunks = Block / 32;
    if (chunk % chunks == 0)
        dst[chunk / chunks * rows + t] = sc[t * (k / Block) + chunk / chunks];
    const Quad *src = in + t * (k / 16) + 2 * chunk;
    const Quad a = src[0], b = src[1];
    out[(chunk * 2) * rows + t] = Quad{a[0], a[1], b[0], b[1]};
    out[(chunk * 2 + 1) * rows + t] = Quad{a[2], a[3], b[2], b[3]};
}

// Put tokens in the lanes so a thread uses one activation scale for
// all its channels. K blocks and both FP32 multiplies stay in order.
// One wave covers 32 tokens and 64 output channels. Stage all K16
// fragments and scales for this quantization block before using them.
template <int Block, bool Audit>
__global__ __launch_bounds__(32)
void prefill_pairs(const U *__restrict__ a, const signed char *__restrict__ w,
                   const signed char *__restrict__ packed, const float *__restrict__ sc,
                   float *__restrict__ out, int rows, int n, int k, int *partial) {
#if defined(__gfx1201__)
    constexpr int span = 16384 / Block;
    constexpr int M = 2, N = 4;
    const int lane = threadIdx.x % 32, side = lane / 16;
    const int r = (blockIdx.x + blockIdx.z * gridDim.x) * 64;
    const int base = blockIdx.y * M * 16 + lane % 16;
    const int nb = k / Block;
    using Frag = int __attribute__((ext_vector_type(2)));
    using Acc = int __attribute__((ext_vector_type(8)));
    float sums[M][N][8] = {};
    constexpr int pairs = Block / 32;
#pragma unroll 1
    for (int j = 0; j < nb; ++j) {
        const int tile = r / span * nb + j;
        Frag x[pairs][M][2], y[pairs][N][2];
        float scales[M];
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const int token = min(base + m * 16, rows - 1);
#pragma unroll
            for (int u = 0; u < pairs; ++u) {
                const auto *src = packed + (j * Block + 32 * u + side * 16) * rows + token * 16;
                __builtin_memcpy(x[u][m], src, 16);
            }
            scales[m] = sc[j * rows + token];
        }
#pragma unroll
        for (int u = 0; u < pairs; ++u) {
#pragma unroll
            for (int c = 0; c < N; ++c) {
                const int channel = r % span + c * 16 + lane % 16;
                const auto *src = w + tile * 16384 + (32 * u + side * 16) * span + channel * 16;
                __builtin_memcpy(y[u][c], src, 16);
            }
        }
        const float ws = asf(a[a[17] + tile]);
        Acc dot[M][N] = {};
#pragma unroll
        for (int u = 0; u < pairs; ++u)
#pragma unroll
            for (int v = 0; v < 2; ++v)
#pragma unroll
                for (int m = 0; m < M; ++m)
#pragma unroll
                    for (int c = 0; c < N; ++c)
                        dot[m][c] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                            true, y[u][c][v], true, x[u][m][v], dot[m][c], false);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const int token = base + m * 16;
#pragma unroll
            for (int c = 0; c < N; ++c) {
                if constexpr (Audit) {
                    const int first = r % span + c * 16 + side * 8;
                    if (token < rows)
                        __builtin_memcpy(partial + token * n * nb + tile * span + first,
                                         &dot[m][c], sizeof(Acc));
                }
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    sums[m][c][i] += float(dot[m][c][i]) * ws * scales[m];
            }
        }
    }
#pragma unroll
    for (int c = 0; c < N; ++c) {
        const int first = r + c * 16 + side * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float factor = scale_at<true>(a, 19, first + i);
#pragma unroll
            for (int m = 0; m < M; ++m)
                sums[m][c][i] *= factor;
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            const int t = base + 16 * m;
            if (t < rows)
                __builtin_memcpy(out + t * n + first, sums[m][c], 32);
        }
    }
#else
    (void)a; (void)w; (void)packed; (void)sc; (void)out; (void)rows; (void)n; (void)k; (void)partial;
#endif
}

bool paired_prefill(const Projection &p, int rows) {
    return p.policy.rdna4 && (p.wave || p.weights.view.codec == Rank) && !p.policy.tiny &&
           !p.residuals && rows >= 48;
}

template <int B, bool Audit>
void launch_pairs(Batch &batch, Projection &p, float *out, int rows, int *partial) {
    auto &s = *p.scratch;
    auto *packed = reinterpret_cast<Quad *>(batch.partial.p);
    pair_tokens<B><<<dim3((rows + 15) / 16, s.k / 512), 256>>>(
        reinterpret_cast<const Quad *>(batch.q.p), packed, rows, s.k, batch.sc.p, batch.h.p);
    const dim3 grid(4, (rows + 31) / 32, s.n / 256);
    prefill_pairs<B, Audit><<<grid, 32>>>(
        p.weights.view.h, batch.w.p, reinterpret_cast<const signed char *>(packed),
        batch.h.p, out, rows, s.n, s.k, partial);
}

template <int B, bool Audit = false>
void launch_batch(Batch &batch, Projection &p, float *out, int rows, int *partial = nullptr) {
    auto &s = *p.scratch;
    if (paired_prefill(p, rows))
        return launch_pairs<B, Audit>(batch, p, out, rows, partial);
    // Wave32 Z2 also reuses fragments on gfx1151. The paired layout above
    // is specific to RDNA4, so use the native WMMA lane order here.
    const bool reuse = (p.policy.rdna4 || p.wave) && rows >= 48;
    if (reuse && p.policy.large) {
        const int chunks = s.k / 16;
        auto *packed = reinterpret_cast<Quad *>(batch.partial.p);
        pack_fragments<<<(rows * chunks + 255) / 256, 256>>>(
            reinterpret_cast<const Quad *>(batch.q.p), packed, rows, chunks);
        // Process all token tiles for 256 gate/up or 128 down channels
        // before moving on to the next slab of weights.
        constexpr int blocks = B == 64 ? 4 : 2;
        dim3 grid(blocks, (rows + 47) / 48, s.n / (64 * blocks));
        batch_dot<B, Audit, 3, 2><<<grid, 64>>>(
            p.weights.view.h, batch.w.p, batch.q.p, batch.sc.p, out, rows, s.n, s.k, partial,
            reinterpret_cast<const signed char *>(packed));
        return;
    }
    auto run = [&]<int Groups>() {
        constexpr int tile = Groups * 16;
        batch_dot<B, Audit, Groups><<<dim3(s.n / 64, (rows + tile - 1) / tile), 128>>>(
            p.weights.view.h, batch.w.p, batch.q.p, batch.sc.p, out, rows, s.n, s.k, partial, nullptr);
    };
    if (reuse)
        run.template operator()<4>();
    else
        run.template operator()<1>();
}

template <int B> void finish_prefill(Batch &batch, Projection &p, float *y, int rows) {
    auto &s = *p.scratch;
    auto &v = p.weights.view;
    const int k = s.k;
    if (p.wave) {
        auto *dst = reinterpret_cast<Quad *>(batch.w.p);
        if (paired_prefill(p, rows))
            wave_z2::expand<B, true><<<s.tiles, 256>>>(v.row(), dst);
        else
            wave_z2::expand<B, false><<<s.tiles, 256>>>(v.row(), dst);
    } else if (v.codec == Rank) {
        auto expand = [&]<bool Paired>() {
            expand_rank<B, Paired><<<s.tiles, 256>>>(
                v.w, reinterpret_cast<const unsigned char *>(v.m), v.d, v.l, v.e,
                U(v.mask), v.per, reinterpret_cast<Quad *>(batch.w.p));
        };
        if (paired_prefill(p, rows))
            expand.template operator()<true>();
        else
            expand.template operator()<false>();
    } else {
        // The Hybrid7 trace produces a checked GEMV alongside recovered bytes.
        H(hipMemcpyAsync(s.q.p, batch.q.p, k, hipMemcpyDeviceToDevice, hipStreamPerThread));
        p.op.run(p.policy, v, s, false, true, batch.w.p);
    }
    launch_batch<B>(batch, p, y, rows);
}

template <int B> void prefill(Batch &batch, Projection &p, const float *x, float *y, int rows) {
    const int k = p.scratch->k;
    const U *a = p.weights.view.h;
    if (k == 6656 && paired_prefill(p, rows)) {
        rotate_pair<B, 0, false><<<rows, 416>>>(a, nullptr, nullptr, nullptr, x, nullptr,
                                                 batch.q.p, batch.sc.p);
    } else {
        const dim3 grid((k / 128 + 3) / 4, rows);
        rotate_batch<B, false><<<grid, 128>>>(a, x, batch.h.p, batch.q.p, batch.sc.p, k);
        rotate_batch<B, true><<<grid, 128>>>(a, x, batch.h.p, batch.q.p, batch.sc.p, k);
    }
    finish_prefill<B>(batch, p, y, rows);
}
