#pragma once
// Hybrid7 layout and plane transform adapted from KRT amd/next/hy.hpp.
// Copyright (c) 2026-2027 Altena Works. SPDX-License-Identifier: MIT.
// See LICENSES/krt-MIT.txt and LICENSES/krt-NOTICE.txt.

// A thread decodes one 64-byte segment once for the whole verification
// window. Dot products stay independent until the two halves of B=128
// meet in LDS. No FP operations occur here.
template <int Block, int Rows, bool Audit, bool Ranked, bool Nt = true>
__device__ __forceinline__ void
verify_segment(const U *body, const unsigned char *meta, const U *dir, const U *table,
               const U *extra, const U *q, int nb, int kb, int tile, int local, int side, U mask,
               int per, int (&sums)[Rows], signed char *recovered) {
    const int tid = threadIdx.x;
    int g = tile * 256 + local * (Block / 64) + side;
    int id = Block == 64 ? g : g / 64 * 64 + side * 32 + local % 32;
    int addr = id / 32 * 256 + id % 32 * 4;
    Quad data[2] = {quad_read<Nt>(body + addr), quad_read<Nt>(body + addr + 128)};
    U lo = g % 16 ? (meta[g - 1] & 127) : 0;
    int count = (meta[g] & 127) - lo;
    U d = dir[g / 32];
    U pos = (d & 0x1ffffff) + (g & 16 ? d >> 25 : 0) + lo;
    Q plane;
    if constexpr (Ranked)
        plane = read_rank<Block>(table, g, mask, per, meta[g]);
    else
        plane = hybrid_plane(table, tile, g % 256);
    U bits[2] = {U(plane), U(plane >> 32)};
    const int stride = nb * (Block / 4);
    q += kb * (Block / 4) + side * 16;
#pragma unroll
    for (int j = 0; j < 16; j++) {
        U v = data[j / 8][j / 2 % 4];
        U flip;
        if constexpr (Ranked)
            flip = ((bits[j / 8] >> (j % 8)) & 0x01010101) << 3;
        else
            flip = ((bits[j / 8] >> (4 * (j % 8)) & 15) * 0x1020408u) & 0x08080808;
        U y = ((v << (4 - 4 * (j % 2))) & 0xf0f0f0f0) ^ flip ^ 0x04040404;
#pragma unroll
        for (int t = 0; t < Rows; t++) {
            // At width seven, broadcast from the replicated 16-lane
            // activation vector to avoid spilling scalar registers.
            if constexpr (Rows == 8) {
                U word = q[t * stride + tid % 16];
                U col = __builtin_amdgcn_permlane16(0, word, j * 0x11111111u, j * 0x11111111u,
                                                    false, false);
                sums[t] = dot4(y, col, sums[t]);
            } else
                sums[t] = dot4(y, q[t * stride + j], sums[t]);
        }
        if constexpr (Audit)
            for (int i = 0; i < 4; i++)
                recovered[g * 64 + j * 4 + i] = static_cast<signed char>(y >> (8 * i)) >> 2;
    }
#pragma unroll
    for (int t = 0; t < Rows; t++)
        sums[t] >>= 2;
    // Each exception adds +/-64 times one signed activation byte.
    // Gather four at a time using lane-local copies of the activation.
#pragma unroll
    for (int j = 0; j < 8; j += 4) {
        U bit = (pos + j) * 7;
        U packed = __builtin_amdgcn_alignbit(extra[bit / 32 + 1], extra[bit / 32], bit % 32);
        U pairs = (packed & 0x3fff) | ((packed & 0xfffc000) << 2);
        U v = (pairs & 0x007f007f) | ((pairs & 0x3f803f80) << 1);
        U valid = min(4, max(0, count - j));
        U coeff = ((v & 0x40404040) * 2 | 0x40404040) & U((1ull << (8 * valid)) - 1);
#pragma unroll
        for (int t = 0; t < Rows; t++) {
            U word = q[t * stride + tid % 16], values[4];
#pragma unroll
            for (int i = 0; i < 4; i++)
                values[i] = __builtin_amdgcn_ds_bpermute((v >> (8 * i)) & 60, word);
            U ab = __builtin_amdgcn_perm(values[1], values[0], (v & 0x0303) | 0x0400);
            U cd = __builtin_amdgcn_perm(values[3], values[2], ((v >> 16) & 0x0303) | 0x0400);
            sums[t] = dot4(coeff, __builtin_amdgcn_perm(cd, ab, 0x05040100), sums[t]);
        }
    }
    for (int j = 8; j < count; j++) {
        U bit = (pos + j) * 7;
        U e = __builtin_amdgcn_alignbit(extra[bit / 32 + 1], extra[bit / 32], bit % 32) & 127;
#pragma unroll
        for (int t = 0; t < Rows; t++)
            sums[t] +=
                (e & 64 ? -64 : 64) * reinterpret_cast<const signed char *>(q + t * stride)[e & 63];
    }
    if constexpr (Audit) {
        for (int j = 0; j < count; j++) {
            U bit = (pos + j) * 7;
            U e = __builtin_amdgcn_alignbit(extra[bit / 32 + 1], extra[bit / 32], bit % 32) & 127;
            recovered[g * 64 + (e & 63)] += e & 64 ? -64 : 64;
        }
    }
}

template <int Block, int Rows, bool Audit = false, bool Ranked = false>
__global__ __launch_bounds__(256) void verify_dot(
    const U *__restrict__ body, const unsigned char *__restrict__ meta, const U *__restrict__ dir,
    const U *__restrict__ table, const U *__restrict__ extra, const U *__restrict__ q,
    int *__restrict__ partial, int nb, int n, signed char *recovered = nullptr, U mask = 0,
    int per = 0) {
    constexpr int span = 16384 / Block;
    int tid = threadIdx.x, local = tid % span;
    int side = __builtin_amdgcn_readfirstlane(tid / span);
    int tile = blockIdx.y * nb + blockIdx.x;
    int sums[Rows] = {};
    verify_segment<Block, Rows, Audit, Ranked>(body, meta, dir, table, extra, q, nb, blockIdx.x,
                                               tile, local, side, mask, per, sums, recovered);
    if constexpr (Block == 128) {
        __shared__ int other[Rows][span];
        if (side) {
#pragma unroll
            for (int t = 0; t < Rows; t++)
                other[t][local] = sums[t];
        }
        __syncthreads();
        if (side)
            return;
#pragma unroll
        for (int t = 0; t < Rows; t++)
            sums[t] += other[t][local];
    }
#pragma unroll
    for (int t = 0; t < Rows; t++)
        partial[t * n * nb + tile * span + local] = sums[t];
}

template <int Block>
__global__ void verify_finish(const U *a, const int *partial, const signed char *q, const float *sc,
                              float *out, int n, int nb) {
    constexpr int span = 16384 / Block;
    int t = blockIdx.y, r = blockIdx.x * 128 + threadIdx.x;
    int base = r / span * nb;
    sc += t * nb;
    partial += t * n * nb;
    float sum = 0;
#pragma unroll 8
    for (int j = 0; j < nb; j++)
        sum += float(partial[(base + j) * span + r % span]) * asf(a[a[17] + base + j]) * sc[j];
    if (a[26])
        for (U u = a[a[21] + r]; u < a[a[21] + r + 1]; u++) {
            int c = a[a[22] + u];
            sum += asf(a[a[23] + u]) * float(q[t * nb * Block + c]) * sc[c / Block];
        }
    out[t * n + r] = sum * scale_at<true>(a, 19, r);
}

template <int Block, int Rows, bool Audit = false>
void launch_verify_dot(Batch &batch, Projection &p, signed char *recovered = nullptr) {
    auto &s = *p.scratch;
    auto &v = p.weights.view;
    if (p.wave) {
        wave_z2::partials<Block, Rows, Audit><<<s.tiles, 256>>>(
            v.row(), reinterpret_cast<const U *>(batch.q.p), batch.partial.p, s.nb, s.n, recovered);
        return;
    }
    if (p.compact) {
        z2::dot<Block, Rows, Audit><<<s.tiles, 256>>>(
            v.w, v.l, reinterpret_cast<const U *>(batch.q.p), batch.partial.p, s.nb, s.n, recovered);
        return;
    }
    auto run = [&]<bool Ranked>() {
        verify_dot<Block, Rows, Audit, Ranked><<<dim3(s.nb, s.n / (16384 / Block)), 256>>>(
            v.w, reinterpret_cast<const unsigned char *>(v.m), v.d, v.l, v.e,
            reinterpret_cast<const U *>(batch.q.p), batch.partial.p, s.nb, s.n, recovered,
            U(v.mask), v.per);
    };
    if (v.codec == Rank)
        run.template operator()<true>();
    else
        run.template operator()<false>();
}

// One group accumulates four rows for 32 output channels. With K=19968,
// the partials would need 156 KiB. Process three runs of 52 K blocks,
// carrying each row's FP32 accumulator across the two boundaries.
template <int Block, bool Nt, bool Down, bool Store, bool Recover, bool Wave>
__device__ __forceinline__ void
verify_rank_rows(RowView w, const U *__restrict__ a, const U *__restrict__ q,
                 const float *__restrict__ sc, float *__restrict__ out, int n, int nb, int group,
                 int *lds, int *partial, signed char *recovered) {
    constexpr int span = 16384 / Block, rows = 4, parts = Block / 64;
    constexpr int sectors = Down ? 3 : 1;
    const int width = Down ? 52 : nb;
    const int tid = threadIdx.x, lane = tid % 32;
    const int side = __builtin_amdgcn_readfirstlane(tid / 32 % parts);
    const int r = group * 32 + lane;
    const int base = group / (span / 32) * nb;
    const int t = tid / 32;
    float sum = 0;
#pragma unroll 1
    for (int sector = 0; sector < sectors; ++sector) {
        const int first = sector * width;
#pragma unroll 1
        for (int j = t / parts; j < width; j += blockDim.x / (32 * parts)) {
            int sums[rows] = {};
            const int kb = first + j;
            if constexpr (Wave) {
                // Each wave decodes a single 64-weight side for four tokens.
                // Only the original scale-block order reaches the FP32 sum.
                const int g = (base + kb) * 256 + (r % span) * parts + side;
                Quad data[4];
                wave_z2::recover<Block>(w, n * nb * parts, g, data);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if constexpr (Recover)
                        reinterpret_cast<Quad *>(recovered)[4 * g + c] = data[c];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
#pragma unroll
                        for (int t = 0; t < rows; ++t) {
                            int off = (t * nb + kb) * (Block / 4) + side * 16 + c * 4 + k;
                            sums[t] = dot4(data[c][k], q[off], sums[t]);
                        }
                    }
                }
            } else {
                verify_segment<Block, rows, Recover, true, Nt>(
                    w.w, reinterpret_cast<const unsigned char *>(w.m), w.d,
                    reinterpret_cast<const U *>(w.l), w.e, q, nb, kb, base + kb, r % span, side,
                    U(w.mask), w.per, sums, recovered);
            }
#pragma unroll
            for (int i = 0; i < rows; i++)
                lds[((i * width + j) * parts + side) * 32 + lane] = sums[i];
        }
        __syncthreads();
        if (t < rows) {
#pragma unroll 4
            for (int j = 0; j < width; j++) {
                int z = lds[(t * width + j) * parts * 32 + lane];
                if constexpr (parts == 2)
                    z += lds[(t * width + j) * parts * 32 + 32 + lane];
                const int kb = first + j;
                if constexpr (Store)
                    partial[t * n * nb + (base + kb) * span + r % span] = z;
                sum += float(z) * asf(a[a[17] + base + kb]) * sc[t * nb + kb];
            }
        }
        if constexpr (Down)
            __syncthreads();
    }
    if (t >= rows)
        return;
    if (a[26])
        for (U u = a[a[21] + r]; u < a[a[21] + r + 1]; u++) {
            int c = a[a[22] + u];
            const auto *values = reinterpret_cast<const signed char *>(q);
            sum += asf(a[a[23] + u]) * float(values[t * nb * Block + c]) * sc[t * nb + c / Block];
        }
    out[t * n + r] = sum * scale_at<true>(a, 19, r);
}

template <int Block, bool Nt, bool Audit, bool Down, bool Wave>
__global__ void verify_fused(RowView w, const U *__restrict__ a, const U *__restrict__ q,
                             const float *__restrict__ sc, float *__restrict__ out, int n, int nb,
                             int *partial, signed char *recovered) {
    extern __shared__ int lds[];
    verify_rank_rows<Block, Nt, Down, Audit, Audit, Wave>(
        w, a, q, sc, out, Down ? 6656 : n, Down ? 156 : nb, blockIdx.x, lds, partial, recovered);
}

template <int Block, bool Audit = false>
void launch_verify_fused(Batch &batch, Projection &p, float *out,
                         signed char *recovered = nullptr) {
    auto &v = p.weights.view;
    auto &s = *p.scratch;
    auto run = [&]<bool Nt, bool Down = false>(int groups) {
        int width = Down ? 52 : s.nb;
        int lds = 4 * width * 32 * (Block / 64) * sizeof(int);
        auto launch = [&]<bool Wave>() {
            verify_fused<Block, Nt, Audit, Down, Wave>
                <<<s.n / 32, groups * 32 * (Block / 64), lds>>>(
                    v.row(), v.h, reinterpret_cast<const U *>(batch.q.p), batch.sc.p, out,
                    s.n, s.nb, batch.partial.p, recovered);
        };
        if (p.wave)
            launch.template operator()<true>();
        else
            launch.template operator()<false>();
    };
    if constexpr (Block == 64)
        run.template operator()<false>(16);
    else if (p.policy.down)
        run.template operator()<false, true>(p.wave && !p.policy.rdna4 ? 13 : 8);
    else if (p.policy.tiny)
        run.template operator()<false>(16);
    else
        run.template operator()<true>(s.k == 4096 ? 4 : 8);
}

template <int Block, int Rows>
void verify_project(Batch &batch, Projection &p, const float *x, float *y) {
    auto &s = *p.scratch;
    auto &v = p.weights.view;
    dim3 grid((s.k / 128 + 3) / 4, Rows);
    rotate_batch<Block, false><<<grid, 128>>>(v.h, x, batch.h.p, batch.q.p, batch.sc.p, s.k);
    rotate_batch<Block, true><<<grid, 128>>>(v.h, x, batch.h.p, batch.q.p, batch.sc.p, s.k);
    if constexpr (Rows == 4) {
        if (p.wave || v.codec == Rank) {
            launch_verify_fused<Block>(batch, p, y);
            return;
        }
    }
    launch_verify_dot<Block, Rows>(batch, p);
    verify_finish<Block>
        <<<dim3(s.n / 128, Rows), 128>>>(v.h, batch.partial.p, batch.q.p, batch.sc.p, y, s.n, s.nb);
}
