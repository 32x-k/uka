#pragma once
// Adapted from KRT amd/next/rank.hpp.
// Copyright (c) 2026-2027 Altena Works. SPDX-License-Identifier: MIT.
// See LICENSES/krt-MIT.txt and LICENSES/krt-NOTICE.txt.

// The Q/K/V/attention gate quartet and the two MLP input projections consume
// the same 6656 floats. Each projection still has its own rotation, quantized
// input and scales. Use disjoint rows of the existing prefill workspace.
struct GroupItem {
    RowView row;
    const U *a;
    float *out;
};

// Pass items separately so a uniform selection doesn't materialize the
// entire array in private memory. Each workgroup owns 32 output channels.
template <int Block, int P, bool Store, int Rows, bool Wave = false>
__global__ __launch_bounds__(32 * P * (Block / 64)) void group_dot(GroupItem a0, GroupItem a1,
                                                                   GroupItem a2, GroupItem a3,
                                                                   const U *__restrict__ x,
                                                                   const float *sc, int *partial) {
    constexpr int parts = Block / 64, span = 16384 / Block, k = 6656, nb = k / Block;
    constexpr bool nt = Block == 128;
    __shared__ int sums[Rows * nb * 32 * parts];
    const int id = blockIdx.x;
    int which, local;
    if constexpr (Block == 64) {
        which = id / (19968 / 32);
        local = id % (19968 / 32);
    } else {
        // 4096 Q, 256 K, 256 V, 4096 gate.
        which = id < 128 ? 0 : id < 136 ? 1 : id < 144 ? 2 : 3;
        local = id - (id < 128 ? 0 : id < 136 ? 128 : id < 144 ? 136 : 144);
    }
    const auto &w = which == 0 ? a0 : which == 1 ? a1 : which == 2 ? a2 : a3;
    x += which * Rows * (k / 4);
    sc += which * Rows * nb;
    if constexpr (Rows == 4) {
        const int n = Block == 64 ? 19968 : (which == 0 || which == 3 ? 4096 : 256);
        verify_rank_rows<Block, true, false, Store, false, Wave>(
            w.row, w.a, x, sc, w.out, n, nb, local, sums,
            partial + which * Rows * Batch::width * nb, nullptr);
        return;
    }
    const int tid = threadIdx.x, lane = tid % 32;
    const int side = __builtin_amdgcn_readfirstlane(tid / 32 % parts);
    const int group = local % (span / 32), t0 = local / (span / 32) * nb;

#pragma unroll 1
    for (int kb = tid / 32 / parts; kb < nb; kb += P) {
        int v;
        if constexpr (Wave) {
            int n = Block == 64 ? 19968 : (which == 0 || which == 3 ? 4096 : 256);
            v = wave_z2::sum<Block>(w.row, x + kb * (Block / 4) + side * 16,
                                    n * nb * parts, t0 + kb, group * 32 + lane, side);
        } else
            v = row_sum<Block, 32, 7, 8, 1, false, nt, false>(
                w.row, x + kb * (Block / 4) + side * 16, t0 + kb, group, side, lane, nullptr, nullptr);
        sums[(kb * parts + side) * 32 + lane] = v;
    }
    __syncthreads();
    if (tid >= 32)
        return;
    const int r = local * 32 + lane;
    float sum = 0;
    const U *a = w.a;
#pragma unroll 8
    for (int j = 0; j < nb; j++) {
        int v = sums[j * parts * 32 + lane];
        if constexpr (parts == 2)
            v += sums[j * parts * 32 + 32 + lane];
        if constexpr (Store)
            partial[which * Batch::width * nb + (t0 + j) * span + r % span] = v;
        sum += float(v) * asf(a[a[17] + t0 + j]) * sc[j];
    }
    if (!Wave && a[26])
        for (U i = a[a[21] + r]; i < a[a[21] + r + 1]; i++) {
            int c = a[a[22] + i];
            sum += asf(a[a[23] + i]) * float(reinterpret_cast<const signed char *>(x)[c]) *
                   sc[c / Block];
        }
    w.out[r] = sum * scale_at<true>(a, 19, r);
}

template <int Block, bool Store = false, int Rows = 1>
bool try_group(Pclq &model, int index, const float *x, std::array<float *, 4> y) {
    constexpr int count = Block == 64 ? 2 : 4;
    bool wave = model.layers[index]->wave;
    for (int i = 0; i < count; i++)
        if (wave ? !model.layers[index + i]->wave : model.layers[index + i]->weights.view.codec != Rank)
            return false;
    auto item = [&](int i) {
        const auto &v = model.layers[index + i]->weights.view;
        return GroupItem{v.row(), v.h, y[i]};
    };
    auto a = item(0), b = item(1), c = item(2 % count), d = item(3 % count);
    auto &batch = *model.batch;
    rotate_pair<Block, Rows, false><<<count * Rows, 832>>>(a.a, b.a, c.a, d.a, x, nullptr,
                                                            batch.q.p, batch.sc.p);
    constexpr int tiles = Block == 64 ? 19968 * 2 / 32 : (4096 + 256) * 2 / 32;
    constexpr int P = Rows == 4 ? (Block == 64 ? 16 : 8) : (Block == 64 ? 8 : 13);
    if (wave) {
        if constexpr (Rows == 4) {
            if (!model.layers[index]->policy.rdna4) {
                // Split 104 K halves evenly across 26 waves on gfx1151.
                constexpr int groups = 26 / (Block / 64);
                group_dot<Block, groups, Store, Rows, true><<<tiles, 32 * 26>>>(
                    a, b, c, d, reinterpret_cast<const U *>(batch.q.p), batch.sc.p, batch.partial.p);
                return true;
            }
        }
        group_dot<Block, P, Store, Rows, true><<<tiles, 32 * P * (Block / 64)>>>(
            a, b, c, d, reinterpret_cast<const U *>(batch.q.p), batch.sc.p, batch.partial.p);
        return true;
    }
    group_dot<Block, P, Store, Rows><<<tiles, 32 * P *(Block / 64)>>>(
        a, b, c, d, reinterpret_cast<const U *>(batch.q.p), batch.sc.p, batch.partial.p);
    return true;
}

void project_qkvg(Pclq &m, int index, const float *x, float *q, float *k, float *v, float *gate,
                  int count, bool kv_only) {
    if (count == 1 && !kv_only && try_group<128>(m, index, x, {q, k, v, gate}))
        return;
    if (count == 4 && !kv_only && try_group<128, false, 4>(m, index, x, {q, k, v, gate}))
        return;
    if (!kv_only)
        project(m, index, x, q, count);
    project(m, index + 1, x, k, count);
    project(m, index + 2, x, v, count);
    if (!kv_only)
        project(m, index + 3, x, gate, count);
}

void project_gate_up(Pclq &m, int index, const float *x, float *gate, float *up, int count) {
    if (count == 1 && try_group<64>(m, index, x, {gate, up}))
        return;
    if (count == 4 && try_group<64, false, 4>(m, index, x, {gate, up}))
        return;
    project(m, index, x, gate, count);
    project(m, index + 1, x, up, count);
}
