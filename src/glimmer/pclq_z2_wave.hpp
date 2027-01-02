#pragma once
#include "pclq_zp4.hpp"
// Z2 disk blocks remain unchanged. At upload, use the Rank32 transform
// for the polar plane. A free endpoint bit selects the complement.
namespace wave_z2 {
template <int Block> bool prepare(Blob &blob, Batch &batch) {
    auto &h = blob.v;
    U tiles = h[2] * h[3] / 16384;
    const U *dir = blob.at(Blob::Weight) + tiles * 1024;
    for (U i = 0; i < tiles * 16; ++i)
        if (dir[i * 5 + 4] >> 31)
            return false;
    auto *table = reinterpret_cast<U *>(batch.h.p);
    auto *planes = reinterpret_cast<Q *>(batch.w.p);
    auto *mask_dev = reinterpret_cast<U *>(batch.partial.p);
    require(h[18] <= batch.h.n && size_t(tiles) * 256 * sizeof(Q) <= batch.w.n, "Z2 workspace");
    H(hipMemcpy(table, blob.at(Blob::Lut), h[18] * sizeof(U), hipMemcpyHostToDevice));
    H(hipMemsetAsync(mask_dev, 0, sizeof(U), hipStreamPerThread));
    unpack_rank<Block><<<tiles, 256>>>(table, planes);
    rank_mask<Block><<<tiles, 256>>>(planes, mask_dev);
    H(hipGetLastError());
    U mask;
    H(hipMemcpy(&mask, mask_dev, sizeof(U), hipMemcpyDeviceToHost));
    const U words = 2 * (256 + (tiles - 1) * popcount(mask) * 8);
    // Four guard words permit the last lane to read an aligned triple.
    U total = (h[12] + 4 + words + 63) & ~63u;
    if (size_t(total) * 32 >= size_t(h[2]) * h[3] * 3 && h[2] != 256)
        return false;
    h.resize(total);
    h[12] += 4;
    h[18] = words;
    h[20] = total;
    h[26] = mask;
    h[27] = 0;
    blob.validate();
    return true;
}

// The physical lane record g already has the two K halves separated.
// Keep each wave's live planes contiguous, including the 128-wide case.
__device__ __forceinline__ U plane_index(U g, U mask, U per) {
    U lane = g % 32;
    U rank = __popc(mask & ((1u << lane) - 1));
    return ((mask >> lane) & 1) ? (32 - per) * 8 + g / 32 * per + rank
                               : (g / 32 % 8) * (32 - per) + lane - rank;
}

template <int Block>
__global__ void convert(Q *lut, const Q *planes, U mask, int per, U *body) {
    constexpr U parts = Block / 64;
    U g = blockIdx.x * 256 + threadIdx.x;
    U row = g / 32 / parts * 32 + g % 32;
    U i = row * parts + (g / 32) % parts;
    bool live = (mask >> (g % 32)) & 1;
    if (live || !blockIdx.x)
        lut[plane_index(g, mask, per)] = planes[i];
    U *dir = body + gridDim.x * 1024 + g / 16 * 5;
    auto ends = reinterpret_cast<unsigned char *>(dir + 1);
    // Only this lane writes its own endpoint. Transform events separately
    // to avoid reading a neighbouring byte concurrently with its update.
    if (!live && planes[i] != planes[i % 256])
        ends[g % 16] |= 128;
}

// Convert an exception's nibble position to the bit-pair order of the
// coalesced uint4. This is a permutation of the low six bits.
__global__ void permute(unsigned char *events, U size) {
    U i = blockIdx.x * 256 + threadIdx.x;
    if (i < size) {
        U e = events[i];
        events[i] = (e & 240) | ((e & 7) << 1) | ((e >> 3) & 1);
    }
}

template <int Block> void finish(Projection &p, Batch &batch, U size) {
    auto &v = p.weights.view;
    auto body = const_cast<U *>(v.w);
    U tiles = p.scratch->tiles;
    convert<Block><<<tiles, 256>>>(reinterpret_cast<Q *>(const_cast<U *>(v.l)),
        reinterpret_cast<Q *>(batch.w.p), U(v.mask), v.per, body);
    if (size)
        permute<<<(size + 255) / 256, 256>>>(
            reinterpret_cast<unsigned char *>(body + tiles * (1024 + 80)), size);
    H(hipGetLastError());
    H(hipStreamSynchronize(hipStreamPerThread));
}

template <int Block, bool Scaled = false>
__device__ __forceinline__ void recover(RowView view, U groups, U i, Quad (&data)[4]) {
    constexpr U parts = Block / 64;
    U g = i / (32 * parts) * (32 * parts) + (i % parts) * 32 + i / parts % 32;
    if (view.m)
        return zp4::unpack<Scaled>(view, g, data);
    const U *dir = view.w + groups * 4 + g / 16 * 5;
    // The byte immediately preceding the first endpoint belongs to
    // the base. Mask it away to keep every lane on the same load path.
    const auto *end = reinterpret_cast<const unsigned char *>(dir + 1) + g % 16;
    U tag = end[0];
    U start = end[-1] & (g % 16 ? 127u : 0u);
    int count = int(tag & 127) - int(start);
    U pos = dir[0] + start;
    const U *events = view.w + groups * 4 + groups / 16 * 5;
    const U *ptr = events + pos / 4;
    U shift = (pos & 3) * 8;
    U a = __builtin_amdgcn_alignbit(ptr[1], ptr[0], shift);
    U b = __builtin_amdgcn_alignbit(ptr[2], ptr[1], shift);
    // Mask unused byte slots once per DWORD. Zero contributes no XOR.
    a &= U((Q(1) << (8 * min(count, 4))) - 1);
    b &= U((Q(1) << (8 * min(max(count - 4, 0), 4))) - 1);
    Quad packed = quad_read<false>(view.w + 4 * g);
    Q bits = view.l[plane_index(g, U(view.mask), view.per)] ^ -Q(tag >> 7);
    Q plane = Q(row_warp<2>(U(bits), threadIdx.x)) |
              (Q(row_warp<2>(U(bits >> 32), threadIdx.x)) << 32);
    Q low = 0, high = 0;
    auto apply = [&](U e) {
        Q bits = Q(e >> 6) << (2 * (e & 31));
        low |= (e & 32) ? 0 : bits;
        high |= (e & 32) ? bits : 0;
    };
#pragma unroll
    for (int j = 0; j < 8; ++j)
        apply(((j < 4 ? a : b) >> ((j % 4) * 8)) & 255);
    for (int j = 8; j < count; ++j)
        apply(reinterpret_cast<const unsigned char *>(events)[pos + j]);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        U x = packed[c];
        U corr = U((c < 2 ? low : high) >> (c % 2 * 32));
        // Replicate all 16 sign bits in parallel. Adjacent two-bit
        // fields cannot carry into each other when multiplying by 3.
        U upper = (((x >> 1) & 0x55555555u) * 3u) ^ corr;
        U even = (x & 0x33333333u) | ((upper << 2) & 0xccccccccu);
        U odd = ((x >> 2) & 0x33333333u) | (upper & 0xccccccccu);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            int j = 4 * c + h;
            U word = (h & 2) ? odd : even;
            U flip = ((U(plane >> (j / 8 * 32)) >> (j % 8)) & 0x01010101) << 3;
            U y = ((word << (4 - 4 * (h % 2))) & 0xf0f0f0f0) | flip | 0x04040404;
            if constexpr (Scaled)
                data[c][h] = y;
            else {
                U six = (y >> 2) & 0x3f3f3f3f;
                data[c][h] = six | ((six & 0x20202020u) * 6u);
            }
        }
    }
}
} // namespace wave_z2

namespace wave_z2 {
template <int Block, int Rows, bool Audit>
__global__ __launch_bounds__(256) void partials(RowView view, const U *q, int *out, int nb, int n,
                                                signed char *recovered) {
    constexpr int span = 16384 / Block;
    int r = threadIdx.x % span, side = threadIdx.x / span;
    int tile = blockIdx.x;
    int i = tile * 256 + r * (Block / 64) + side;
    Quad data[4];
    recover<Block>(view, gridDim.x * 256, i, data);
    if constexpr (Audit)
        for (int j = 0; j < 4; ++j)
            reinterpret_cast<Quad *>(recovered)[4 * i + j] = data[j];
    q += tile % nb * (Block / 4) + side * 16;
    int sums[Rows] = {};
#pragma unroll
    for (int j = 0; j < 16; ++j)
        for (int t = 0; t < Rows; ++t)
            sums[t] = dot4(data[j / 4][j % 4], q[t * nb * (Block / 4) + j], sums[t]);
    if constexpr (Block == 128) {
        __shared__ int other[Rows][span];
        if (side)
            for (int t = 0; t < Rows; ++t)
                other[t][r] = sums[t];
        __syncthreads();
        if (side)
            return;
        for (int t = 0; t < Rows; ++t)
            sums[t] += other[t][r];
    }
    for (int t = 0; t < Rows; ++t)
        out[t * n * nb + tile * span + r] = sums[t];
}

template <int Block, bool Paired>
__global__ __launch_bounds__(256) void expand(RowView view, Quad *out) {
    constexpr int span = 16384 / Block;
    int row = threadIdx.x % span, side = threadIdx.x / span;
    int tile = blockIdx.x;
    int g = tile * 256 + row * (Block / 64) + side;
    Quad data[4];
    recover<Block>(view, gridDim.x * 256, g, data);
    if constexpr (Paired) {
        // Pack K16 pairs like the activation tiles. Neighbouring lanes
        // read consecutive channels within a scale tile.
#pragma unroll
        for (int c = 0; c < 4; c += 2) {
            const int offset = tile * 1024 + (side * 4 + c) * span + row;
            Quad a = data[c], b = data[c + 1];
            out[offset] = Quad{a[0], a[1], b[0], b[1]};
            out[offset + span] = Quad{a[2], a[3], b[2], b[3]};
        }
    } else {
#pragma unroll
        for (int i = 0; i < 4; i++)
            out[g * 4 + i] = data[i];
    }
}

template <int Block>
__device__ __forceinline__ int sum(RowView view, const U *q, int groups, int tile, int row, int side) {
    Quad data[4];
    recover<Block, true>(view, groups, tile * 256 + row * (Block / 64) + side, data);
    int a = 0, b = 0;
#pragma unroll
    for (int j = 0; j < 16; j += 2) {
        a = dot4(data[j / 4][j % 4], q[j], a);
        b = dot4(data[j / 4][j % 4 + 1], q[j + 1], b);
    }
    return (a + b) >> 2;
}

template <int Block, int P, bool Store>
__global__ __launch_bounds__(32 * P * (Block / 64)) void fused(
        RowView view, const U *a, const U *q, const float *sc, int *partial, float *out, int nb) {
    constexpr int parts = Block / 64, span = 16384 / Block;
    extern __shared__ int sums[];
    int tid = threadIdx.x, lane = tid % 32, side = tid / 32 % parts;
    int r = blockIdx.x * 32 + lane, row = r % span, t0 = r / span * nb;
    int groups = gridDim.x * 32 * nb * parts;
#pragma unroll 1
    for (int kb = tid / 32 / parts; kb < nb; kb += P)
        sums[(kb * parts + side) * 32 + lane] =
            sum<Block>(view, q + kb * (Block / 4) + side * 16, groups, t0 + kb, row, side);
    __syncthreads();
    if (tid >= 32)
        return;
    float y = 0;
#pragma unroll 8
    for (int j = 0; j < nb; ++j) {
        int v = sums[j * parts * 32 + lane];
        if constexpr (parts == 2)
            v += sums[j * parts * 32 + 32 + lane];
        if constexpr (Store)
            partial[(t0 + j) * span + row] = v;
        y += float(v) * asf(a[a[17] + t0 + j]) * sc[j];
    }
    out[r] = y * scale_at<true>(a, 19, r);
}

template <int Block, bool Store>
void launch(Projection &p, const U *q, const float *sc, int *partial, float *out) {
    auto &s = *p.scratch;
    auto &v = p.weights.view;
    auto go = [&]<int P>() {
        constexpr int parts = Block / 64;
        fused<Block, P, Store><<<s.n / 32, 32 * P * parts, s.nb * 32 * parts * sizeof(int)>>>(
            v.row(), v.h, q, sc, partial, out, s.nb);
    };
    if constexpr (Block == 64)
        go.template operator()<8>();
    else if (p.policy.down)
        go.template operator()<16>();
    else
        go.template operator()<8>();
}
} // namespace wave_z2
