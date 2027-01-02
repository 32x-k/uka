#pragma once
// Integer WMMA verification for eight or sixteen tokens on gfx1201.
// Registers carry the reconstructed bytes directly into the dot products.
// Adapted from KRT amd/next/{hy,rank}.hpp.
// Copyright (c) 2026-2027 Altena Works. SPDX-License-Identifier: MIT.
// See LICENSES/krt-MIT.txt and LICENSES/krt-NOTICE.txt.

template <int Block, int Rows, bool NT, bool Audit, int P, int NB, int Sector, bool Pair,
          bool Transpose, int Unroll, bool Z2>
__global__ __launch_bounds__(P * 32) void rank_wmma(
    RowView view, const signed char *__restrict__ q,
    const U *__restrict__ a, const float *__restrict__ sc, float *__restrict__ y,
    int n, int *partial, signed char *recovered) {
#if defined(__gfx1201__)
    constexpr int nb = NB;
    constexpr int sides = Pair ? 2 : 1;
    static_assert(P >= Rows);
    // Consecutive K sectors share the same LDS. Each one holds at most
    // 416 sets of 32 integers. With Pair a wave accumulates both
    // halves of a 128-byte block before it touches LDS.
    constexpr int span = 16384 / Block, parts = Block / 64 / sides, sector = Sector;
    static_assert(Rows * sector * parts <= 416 && nb % sector == 0);
    __shared__ __align__(16) int lds[Rows * sector * parts * 32];
    int lane = threadIdx.x % 32, tid = threadIdx.x / 32, upper = lane / 16;
    int r = blockIdx.x * 32 + lane;
    int base = blockIdx.x / (span / 32) * nb;
    int local = r % span;
    float result_y = 0;
#pragma unroll 1
    for (int start = 0; start < nb; start += sector) {
        int num = min(sector, nb - start);
#pragma unroll 1
        for (int step = tid; step < num * parts; step += P) {
            int kb = start + step / parts;
            using Acc = int __attribute__((ext_vector_type(8)));
            using Frag = int __attribute__((ext_vector_type(2)));
            Acc sums[2] = {};
#pragma unroll
            for (int side_idx = 0; side_idx < sides; side_idx++) {
                int side = side_idx + __builtin_amdgcn_readfirstlane(step % parts);
                int tile = base + kb;
                int g = tile * 256 + local * (Block / 64) + side;
                Quad data[4];
                if constexpr (Z2) {
                    // Directory and event planes follow all 64-weight groups.
                    // Their offsets use the whole projection, including both K halves.
                    wave_z2::recover<Block>(view, n * NB * (Block / 64), g, data);
                } else {
                    recover_rank<Block, NT, Rows == 16 && NB != 156 && NB != 32>(
                        view.w, reinterpret_cast<const unsigned char *>(view.m), view.d,
                        reinterpret_cast<const U *>(view.l),
                        view.e, U(view.mask), view.per, g, local, side, data);
                }
#pragma unroll
                for (int chunk = 0; chunk < 4; chunk++) {
                    const Quad &result = data[chunk];
                    if constexpr (Audit)
                        reinterpret_cast<Quad *>(recovered)[g * 4 + chunk] = result;
                    // Two 16-channel fragments per wave. Exchange the inner
                    // halves so each half-wave supplies its own eight K bytes.
                    Frag left, right, x;
#pragma unroll
                    for (int i = 0; i < 2; i++) {
                        U share = upper ? result[i] : result[i + 2];
                        U other = __builtin_amdgcn_permlanex16(0, share, 0x76543210u, 0xfedcba98u,
                                                               false, false);
                        left[i] = upper ? other : result[i];
                        right[i] = upper ? result[i + 2] : other;
                    }
                    int token = lane % Rows;
                    __builtin_memcpy(
                        &x, q + (token * nb + kb) * Block + side * 64 + chunk * 16 + upper * 8, 8);
                    if constexpr (Transpose) {
                        sums[0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                            true, left, true, x, sums[0], false);
                        sums[1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                            true, right, true, x, sums[1], false);
                    } else {
                        sums[0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                            true, x, true, left, sums[0], false);
                        sums[1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                            true, x, true, right, sums[1], false);
                    }
                }
            }
            if constexpr (Transpose) {
                // With swapped operands each lane owns eight adjacent
                // channels. Rotate each row by four int32s to spread
                // simultaneous vector stores over the LDS banks.
                int token = lane % 16;
                if (token < Rows) {
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        int col = upper * 8 + (i / 2) * 16 + (i % 2) * 4;
                        int off = (token * sector * parts + step) * 32 + (col + 4 * token) % 32;
                        Quad val = __builtin_bit_cast(
                            Quad, __builtin_shufflevector(sums[i / 2], sums[i / 2], 0, 1, 2, 3));
                        if (i % 2)
                            val = __builtin_bit_cast(
                                Quad,
                                __builtin_shufflevector(sums[i / 2], sums[i / 2], 4, 5, 6, 7));
                        *reinterpret_cast<Quad *>(lds + off) = val;
                    }
                }
            } else {
                // Rows=8 duplicates the left half of the token tile.
                // Only the first eight accumulator rows are live.
                if (Rows == 16 || !upper) {
#pragma unroll
                    for (int i = 0; i < 8; i++) {
                        int off = ((upper * 8 + i) * sector * parts + step) * 32 + lane % 16;
                        lds[off] = sums[0][i];
                        lds[off + 16] = sums[1][i];
                    }
                }
            }
        }
        __syncthreads();
        // A wave owns the same output token through all sectors. Carry
        // its FP32 sum forward across barriers, in the old K-block order.
        if (tid < Rows) {
#pragma unroll Unroll
            for (int j = 0; j < num; ++j) {
                int offset =
                    (tid * sector + j) * parts * 32 + (Transpose ? (lane + 4 * tid) % 32 : lane);
                int v = lds[offset];
                if constexpr (parts == 2)
                    v += lds[offset + 32];
                if constexpr (Audit)
                    partial[tid * n * nb + (base + start + j) * span + local] = v;
                result_y += float(v) * asf(a[a[17] + base + start + j]) * sc[tid * nb + start + j];
            }
        }
        __syncthreads();
    }
    if (tid >= Rows)
        return;
    if (a[26])
        for (U u = a[a[21] + r]; u < a[a[21] + r + 1]; u++) {
            int c = a[a[22] + u];
            result_y +=
                asf(a[a[23] + u]) * float(q[tid * nb * Block + c]) * sc[tid * nb + c / Block];
        }
    y[tid * n + r] = result_y * scale_at<true>(a, 19, r);
#else
    (void)view;
    (void)q;
    (void)a;
    (void)sc;
    (void)y;
    (void)n;
    (void)partial;
    (void)recovered;
#endif
}

bool use_wide_wmma(const Projection &p, int rows) {
    return p.policy.rdna4 && (p.wave || p.weights.view.codec == Rank) &&
           (rows == 16 || (rows == 8 && !p.policy.tiny));
}

template <int Rows, bool Audit = false>
void verify_wide(Batch &b, Projection &p, const float *x, float *y, int *partial = nullptr,
                 signed char *w = nullptr, const float *gate = nullptr) {
    auto &s = *p.scratch;
    auto &v = p.weights.view;
    if (s.k == 6656) {
        auto rotate = [&]<int Block>() {
            rotate_pair<Block, 0, false>
                <<<Rows, 416>>>(v.h, nullptr, nullptr, nullptr, x, nullptr, b.q.p, b.sc.p);
        };
        if (s.b == 64)
            rotate.template operator()<64>();
        else
            rotate.template operator()<128>();
    } else if (gate && !p.policy.down) {
        rotate_pair<128, 0, true>
            <<<Rows, 256>>>(v.h, nullptr, nullptr, nullptr, x, gate, b.q.p, b.sc.p);
    } else {
        dim3 grid((s.k / 128 + 3) / 4, Rows);
        if (gate)
            rotate_down<<<grid, 128>>>(v.h, x, gate, b.h.p);
        else
            rotate_batch<128, false><<<grid, 128>>>(v.h, x, b.h.p, b.q.p, b.sc.p, s.k);
        rotate_batch<128, true><<<grid, 128>>>(v.h, x, b.h.p, b.q.p, b.sc.p, s.k);
    }

    auto run = [&]<int Block, bool NT, int P, int NB, int Sector, bool Pair, bool Transpose,
                   int Unroll>() {
        auto launch = [&]<bool Z2>() {
            rank_wmma<Block, Rows, NT, Audit, P, NB, Sector, Pair, Transpose, Unroll, Z2>
                <<<s.n / 32, P * 32>>>(v.row(), b.q.p, v.h, b.sc.p, y, s.n, partial, w);
        };
        if (p.wave)
            launch.template operator()<true>();
        else
            launch.template operator()<false>();
    };
    if (s.b == 64) {
        run.template operator()<64, Rows == 16, 26, 104, 416 / Rows, false, true,
                                Rows == 16 ? 8 : 4>();
    } else if (p.policy.down) {
        run.template operator()<128, false, Rows == 8 ? 16 : 26, 156, 416 / Rows, true, true, 4>();
    } else if (s.k == 4096) {
        run.template operator()<128, true, 16, 32, Rows == 8 ? 32 : 8, Rows == 8, Rows == 16, 4>();
    } else if (p.policy.tiny) {
        run.template operator()<128, false, 26, 52, 416 / Rows, true, true, 4>();
    } else {
        run.template operator()<128, true, 16, 52, 416 / Rows, true, Rows == 16, 4>();
    }
}
