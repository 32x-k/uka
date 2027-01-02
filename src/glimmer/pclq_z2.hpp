#pragma once
// Adapted from KRT amd/next/{hy,rank,repack}.hpp.
// Copyright (c) 2026-2027 Altena Works. SPDX-License-Identifier: MIT.
// See LICENSES/krt-MIT.txt and LICENSES/krt-NOTICE.txt.

// Each of 256 lanes reconstructs a 64-bit plane. For Block=128 the
// two halves of one channel live in different waves.
__device__ __forceinline__ Q hybrid_plane(const U *table, int tile, int local) {
    int tid = threadIdx.x;
    const U *stream = table + 4096 + tile * 68;
    __shared__ U planes[512];
    U a = row_warp<2>(np_ps_word(stream, table, tid), tid);
    U b = row_warp<2>(np_ps_word(stream, table, tid + 256), tid);
    planes[tid] = a ^ b;
    planes[tid + 256] = b;
    __syncthreads();
#pragma unroll
    for (int step = 32; step < 256; step *= 2) {
        int j = 2 * tid - (tid & (step - 1));
        planes[j] ^= planes[j + step];
        __syncthreads();
    }
    int at = 2 * local;
    return Q(planes[at] ^ table[8 * at + 6]) | (Q(planes[at + 1] ^ table[8 * at + 14]) << 32);
}

// Z2 encodes the signed, PS-independent nibbles in Hybrid physical order.
// Slot 1 contains 16 bytes per group of 64 weights, followed by one
// 32-bit base and 16 byte endpoints per 16 groups, then byte exceptions.
// The remaining slots (including the polar LUT) are immutable.
namespace z2 {
constexpr U magic = 0x32415a55;

inline void encode(Blob &blob) {
    auto &h = blob.v;
    const U groups = h[2] * h[3] / 64;
    require(h[1] == Combined && h[7] == 7 && h[24] == 0 && h[15] == groups * 8 &&
            groups % 16 == 0 && h[9] + h[15] == h[10], "Z2 input layout");
    const U *src = blob.at(Blob::Weight);
    vector<U> body(groups * 4 + groups / 16 * 5);
    vector<unsigned char> events;
    events.reserve(groups * 4);
    for (U g = 0; g < groups; ++g) {
        U *dir = body.data() + groups * 4 + g / 16 * 5;
        if (g % 16 == 0)
            dir[0] = events.size();
        for (U w = 0; w < 8; ++w) {
            // Coalesce the two wave-interleaved quads into one lane record.
            U x = src[g / 32 * 256 + g % 32 * 4 + (w / 4) * 128 + w % 4];
            body[g * 4 + w / 2] |= (x & 0x33333333u) << (2 * (w % 2));
            // Sign-extend the low two bits, then record only different high pairs.
            U diff = (x ^ ((x & 0x22222222u) * 6u)) & 0xccccccccu;
            while (diff) {
                U shift = __builtin_ctz(diff) & ~3u;
                U correction = (diff >> (shift + 2)) & 3;
                events.push_back((correction << 6) | (w * 8 + shift / 4));
                diff &= ~(15u << shift);
            }
        }
        U end = events.size() - dir[0];
        require(end <= 255, "Z2 directory overflow");
        dir[1 + g % 16 / 4] |= end << (8 * (g % 4));
    }
    size_t fixed = body.size();
    body.resize((fixed + (events.size() + 3) / 4 + 3) & ~size_t(3));
    if (!events.empty())
        memcpy(body.data() + fixed, events.data(), events.size());
    require(body.size() < h[15], "Z2 expansion");
    // No Hybrid overflow stream is allowed. Drop its tags, directory
    // and guards. Only side data, the Z2 body and the PS LUT survive.
    vector<U> lut(blob.at(Blob::Lut), blob.at(Blob::Lut) + h[18]);
    h.resize(h[9]);
    for (int slot = 1; slot < 6; ++slot)
        h[8 + slot] = h[14 + slot] = 0;
    h[20] = 0;
    blob.add(Blob::Weight, body);
    blob.add(Blob::Lut, lut);
    h[29] = magic;
    h[30] = events.size();
    blob.seal();
}

inline void validate(const Blob &blob) {
    const auto &h = blob.v;
    U groups = h[2] * h[3] / 64;
    U fixed = groups * 4 + groups / 16 * 5;
    require(h[29] == magic && h[24] == 0 && h[18] == 4097 + groups / 256 * 68 &&
            h[15] >= fixed && h[30] <= (h[15] - fixed) * 4,
            "Z2 payload");
    const U *dir = blob.at(Blob::Weight) + groups * 4;
    U cursor = 0;
    for (U g = 0; g < groups; g += 16, dir += 5) {
        require(dir[0] == cursor, "Z2 base");
        auto ends = reinterpret_cast<const unsigned char *>(dir + 1);
        for (int j = 1; j < 16; ++j)
            require(ends[j] >= ends[j - 1], "Z2 endpoints");
        cursor += ends[15];
    }
    require(cursor == h[30], "Z2 exception count");
}

// Wave32, one lane per 64 weights. Reconstruct only in registers.
template <int Block, int Rows, bool Trace>
__global__ __launch_bounds__(256) void dot(const U *__restrict__ body, const U *table,
                                          const U *q, int *partial, int nb, int n,
                                          signed char *recovered) {
    constexpr int span = 16384 / Block;
    U tile = blockIdx.x;
    U groups = gridDim.x * 256;
    U lane = threadIdx.x % span, side = threadIdx.x / span;
    U local = lane * (Block / 64) + side;
    U g = tile * 256 + (lane / 32 * (Block / 64) + side) * 32 + lane % 32;
    const U *dir = body + groups * 4 + (g / 16) * 5;
    auto ends = reinterpret_cast<const unsigned char *>(dir + 1);
    auto events = reinterpret_cast<const unsigned char *>(body + groups * 4 + groups / 16 * 5);
    U start = g % 16 ? ends[g % 16 - 1] : 0;
    U end = ends[g % 16];
    U base = dir[0];
    using V = U __attribute__((ext_vector_type(4)));
    V packed = reinterpret_cast<const V *>(body)[g];
    V lo = packed & 0x33333333u;
    V hi = (packed >> 2) & 0x33333333u;
    lo |= (lo & 0x22222222u) * 6u;
    hi |= (hi & 0x22222222u) * 6u;
    for (U i = start; i < end; ++i) {
        U e = events[base + i];
        U corr = (e >> 6) << (4 * (e & 7) + 2);
#pragma unroll
        for (U j = 0; j < 4; ++j) {
            lo[j] ^= ((e >> 3) & 7) == 2 * j ? corr : 0;
            hi[j] ^= ((e >> 3) & 7) == 2 * j + 1 ? corr : 0;
        }
    }
    Q plane = hybrid_plane(table, tile, local);
    q += tile % nb * (Block / 4) + side * 16;
    int sums[Rows] = {};
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        U v = (j & 2) ? hi[j / 4] : lo[j / 4];
        U flip = ((U(plane >> (4 * j)) & 15) * 0x1020408u) & 0x08080808;
        U y = ((v << (4 - 4 * (j % 2))) & 0xf0f0f0f0) ^ flip ^ 0x04040404;
#pragma unroll
        for (int t = 0; t < Rows; ++t)
            sums[t] = dot4(y, q[t * nb * (Block / 4) + j], sums[t]);
        if constexpr (Trace)
            for (int i = 0; i < 4; ++i)
                recovered[(tile * 256 + local) * 64 + j * 4 + i] =
                    static_cast<signed char>(y >> (8 * i)) >> 2;
    }
    if constexpr (Block == 128) {
        __shared__ int other[Rows][span];
        if (side)
            for (int t = 0; t < Rows; ++t)
                other[t][lane] = sums[t];
        __syncthreads();
        if (side)
            return;
        for (int t = 0; t < Rows; ++t)
            sums[t] += other[t][lane];
    }
    for (int t = 0; t < Rows; ++t)
        partial[t * n * nb + tile * span + lane] = sums[t] >> 2;
}

template <int Block> Action action(int index) {
    return {"z2", index, Bytes, false, true, false,
            [](const View &v, const Input &x, bool trace, signed char *dbg) {
                if (trace)
                    dot<Block, 1, true><<<x.tiles, 256>>>(v.w, v.l, x.px(), x.z.p, x.nb, x.n, dbg);
                else
                    dot<Block, 1, false><<<x.tiles, 256>>>(v.w, v.l, x.px(), x.z.p, x.nb, x.n, nullptr);
            }};
}
} // namespace z2
