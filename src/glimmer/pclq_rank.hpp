#pragma once
// Adapted from KRT amd/next/{hy,rank,repack}.hpp.
// Copyright (c) 2026-2027 Altena Works. SPDX-License-Identifier: MIT.
// See LICENSES/krt-MIT.txt and LICENSES/krt-NOTICE.txt.

__device__ __forceinline__ U rank_transpose(U word) {
    U out = 0;
#pragma unroll
    for (int bit = 0; bit < 4; bit++) {
        U x = (word >> bit) & 0x11111111u;
        x = (x | (x >> 3)) & 0x03030303u;
        x = (x | (x >> 6)) & 0x000f000fu;
        out |= ((x | (x >> 12)) & 255u) << (8 * bit);
    }
    return out;
}

// The XOR butterfly is its own inverse. Factor the inter-row transform
// out at upload so decode only needs the five wave-local steps.
template <int Block> __global__ void unpack_rank(const U *table, Q *planes) {
    constexpr int parts = Block / 64;
    int tid = threadIdx.x;
    int g = (tid % (256 / parts)) * parts + tid / (256 / parts);
    Q bits = hybrid_plane(table, blockIdx.x, g);
    U lo = row_warp<2>(rank_transpose(U(bits)), tid);
    U hi = row_warp<2>(rank_transpose(U(bits >> 32)), tid);
    planes[blockIdx.x * 256 + g] = Q(lo) | (Q(hi) << 32);
}

// If all tiles use a lane's first plane or its exact complement,
// store it once, with a complement flag in the unused high tag bit.
template <int Block> __global__ void rank_mask(const Q *planes, U *mask) {
    constexpr int parts = Block / 64;
    int tid = threadIdx.x;
    int i = (tid % (256 / parts)) * parts + tid / (256 / parts);
    Q delta = planes[blockIdx.x * 256 + i] ^ planes[i];
    U live = __ballot(delta != 0 && delta != ~Q(0));
    if (tid % 32 == 0 && live)
        atomicOr(mask, live);
}

template <int Block> __device__ __forceinline__ int rank_index(int g, U mask, int per) {
    constexpr int parts = Block / 64;
    int row = g / parts, lane = row % 32;
    int rank = __popc(mask & ((1u << lane) - 1));
    if ((mask >> lane) & 1)
        return 256 - per * 8 + ((row / 32) * per + rank) * parts + g % parts;
    return ((g % 256 / parts / 32) * (32 - per) + lane - rank) * parts + g % parts;
}

template <int Block>
__global__ void pack_rank(const Q *planes, U mask, int per, Q *lut, unsigned char *tags) {
    int g = blockIdx.x * 256 + threadIdx.x;
    bool live = (mask >> (g / (Block / 64) % 32)) & 1;
    if (live || !blockIdx.x)
        lut[rank_index<Block>(g, mask, per)] = planes[g];
    tags[g] = (tags[g] & 127) | ((!live && planes[g] != planes[g % 256]) ? 128 : 0);
}

template <int Block>
__device__ __forceinline__ Q read_rank(const U *lut, int g, U mask, int per, U tag) {
    Q bits = reinterpret_cast<const Q *>(lut)[rank_index<Block>(g, mask, per)] ^ -Q(tag >> 7);
    return Q(row_warp<2>(U(bits), threadIdx.x)) |
           (Q(row_warp<2>(U(bits >> 32), threadIdx.x)) << 32);
}

// Use only existing transient prefill buffers while loading. The on-disk
// Hybrid7 cache is immutable. Replace the PS table in the device blob
// only if the entire aligned Rank32 projection fits the 5 bpw cap.
template <int Block> bool prepare_rank(Blob &blob, Batch &batch) {
    auto &h = blob.v;
    int tiles = h[2] * h[3] / 16384;
    require(h[18] == 4096u + 68u * tiles + 1u && h[16] == 64u * tiles && h[7] == 7,
            "Hybrid7 plane dimensions");
    // The branch-free prefix reads three DWORDs even at the end of
    // the correction stream, including a final run of length zero.
    if (h[19] < (Q(h[24]) * 7 + 31) / 32 + 3)
        return false;
    auto *table = reinterpret_cast<U *>(batch.h.p);
    auto *planes = reinterpret_cast<Q *>(batch.w.p);
    auto *mask_dev = reinterpret_cast<U *>(batch.partial.p);
    require(h[18] <= batch.h.n && size_t(tiles) * 256 * sizeof(Q) <= batch.w.n, "rank workspace");
    H(hipMemcpy(table, blob.at(Blob::Lut), h[18] * sizeof(U), hipMemcpyHostToDevice));
    H(hipMemsetAsync(mask_dev, 0, sizeof(U), hipStreamPerThread));
    unpack_rank<Block><<<tiles, 256>>>(table, planes);
    rank_mask<Block><<<tiles, 256>>>(planes, mask_dev);
    H(hipGetLastError());
    U mask;
    H(hipMemcpy(&mask, mask_dev, sizeof(U), hipMemcpyDeviceToHost));
    U raw = popcount(mask) * 8;
    U words = 2 * (256 + (tiles - 1) * raw);
    U offset = h[12] + words;
    U total = (offset + h[19] + 63) / 64 * 64;
    if (size_t(total) * 32 >= size_t(h[2]) * h[3] * 5)
        return false;
    U old = h[13], len = h[19];
    if (total > h.size())
        h.resize(total);
    memmove(h.data() + offset, h.data() + old, len * sizeof(U));
    h.resize(total);
    h[1] = Rank;
    h[6] = 32;
    h[13] = offset;
    h[18] = words;
    h[20] = total;
    h[26] = mask;
    h[27] = 0;
    h[28] = raw;
    blob.validate();
    return true;
}

template <int Block> void finish_rank(Projection &p, Batch &batch) {
    auto &storage = p.weights;
    auto &v = storage.view;

    auto *lut = reinterpret_cast<Q *>(const_cast<U *>(v.l));
    auto *tags = reinterpret_cast<unsigned char *>(const_cast<U *>(v.m));
    pack_rank<Block>
        <<<p.scratch->tiles, 256>>>(reinterpret_cast<Q *>(batch.w.p), U(v.mask), v.per, lut, tags);
    H(hipGetLastError());
    H(hipStreamSynchronize(hipStreamPerThread));
}

#include "pclq_z2_wave.hpp"

// Fused Rank32 moves the block sums through LDS directly into the
// original ordered FP32 reduction. Keep the unfused trace for audit.
template <int Block, int P, bool Nt, bool Store>
void fused_rank(Projection &p, const float *x, float *y) {
    auto &s = *p.scratch;
    auto &v = p.weights.view;
    dim3 grid((s.k / 128 + 3) / 4);
    rotate_batch<Block, false><<<grid, 128>>>(v.h, x, s.h.p, s.q.p, s.sc.p, s.k);
    rotate_batch<Block, true><<<grid, 128>>>(v.h, x, s.h.p, s.q.p, s.sc.p, s.k);
    if (p.wave)
        return wave_z2::launch<Block, Store>(p, s.px(), s.sc.p, s.z.p, y);
    constexpr int threads = 32 * P * (Block / 64);
    row_fused<Block, 7, 8, P, false, Nt, Store, false>
        <<<s.n / 32, threads, s.nb * 32 * (Block / 64) * sizeof(int)>>>(
            v.row(), v.h, s.px(), s.sc.p, s.z.p, y, s.nb, nullptr);
}

// The 4096 x 6656 Q and gate matrices use four K groups. The two
// MLP matrices and small K/V projections use cached reads.
template <bool Store = false> void project_rank(Projection &p, const float *x, float *y) {
    auto &s = *p.scratch;
    if (s.b == 64)
        fused_rank<64, 8, false, Store>(p, x, y);
    else if (p.policy.down)
        fused_rank<128, 16, false, Store>(p, x, y);
    else if (p.policy.tiny)
        fused_rank<128, 8, false, Store>(p, x, y);
    else if (s.k == 4096)
        fused_rank<128, 8, true, Store>(p, x, y);
    else
        fused_rank<128, 4, true, Store>(p, x, y);
}

// Expand without a throwaway GEMV. Each correction is a signed multiple
// of 64, so only the high two bits of each recovered byte can change.
// low/high hold 64 independent two-bit counters modulo four. Repeated
// positions carry into high before low toggles. The sign of the original
// six-bit value supplies the initial two sign-extension bits.
template <int Block, bool Nt, bool PackedSign = false>
__device__ __forceinline__ void recover_rank(const U *body, const unsigned char *meta, const U *dir,
                                             const U *table, const U *extra, U mask, int per, int g,
                                             int row, int side, Quad (&out)[4]) {
    int id = Block == 64 ? g : g / 64 * 64 + side * 32 + row % 32;
    int addr = id / 32 * 256 + id % 32 * 4;
    Quad data[2] = {quad_read<Nt>(body + addr), quad_read<Nt>(body + addr + 128)};
    U tag = meta[g];
    U lo = g % 16 ? (meta[g - 1] & 127) : 0;
    int count = (tag & 127) - lo;
    U d = dir[g / 32];
    U pos = (d & 0x1ffffff) + (g & 16 ? d >> 25 : 0) + lo;
    Q plane = read_rank<Block>(table, g, mask, per, tag);
    // Eight corrections fit in 56 bits. Feed independent even/odd
    // chains, then add the two modulo-four counts with a carry.
    const U first = (pos * 7) / 32, shift = (pos * 7) % 32;
    const U x = extra[first], y1 = extra[first + 1], z = extra[first + 2];
    const U a = __builtin_amdgcn_alignbit(y1, x, shift);
    const U b = __builtin_amdgcn_alignbit(z, y1, shift);
    const U upper = (a >> 28) | (b << 4);
    Q lows[2]{}, highs[2]{};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const U ex = ((i < 4 ? a : upper) >> (7 * (i % 4))) & 127u;
        Q index = Q(i < count) << (ex & 63);
        highs[i % 2] ^= (lows[i % 2] & index) ^ (ex & 64 ? index : 0);
        lows[i % 2] ^= index;
    }
    Q low = lows[0] ^ lows[1], high = highs[0] ^ highs[1] ^ (lows[0] & lows[1]);
#pragma unroll 1
    for (int i = 8; i < count; i++) {
        U bit = (pos + i) * 7;
        U ex = __builtin_amdgcn_alignbit(extra[bit / 32 + 1], extra[bit / 32], bit % 32) & 127;
        Q index = Q(1) << (ex & 63);
        high ^= (low & index) ^ (ex & 64 ? index : 0);
        low ^= index;
    }
#pragma unroll
    for (int chunk = 0; chunk < 4; chunk++) {
        Quad result;
#pragma unroll
        for (int h = 0; h < 4; h++) {
            int j = chunk * 4 + h;
            U word = data[j / 8][j / 2 % 4];
            U flip = ((U(plane >> (j / 8 * 32)) >> (j % 8)) & 0x01010101) << 3;
            U y = ((word << (4 - 4 * (j % 2))) & 0xf0f0f0f0) ^ flip ^ 0x04040404;
            // Spread the next four counter bits across the four bytes.
            U l = (U(low >> (j * 4)) & 15) * 0x8102040u & 0x40404040;
            U hi = (U(high >> (j * 4)) & 15) * 0x10204080u & 0x80808080;
            if constexpr (PackedSign) {
                U six = (y >> 2) & 0x3f3f3f3fu;
                U neg = (six & 0x20202020u) * 6u;
                result[h] = six | (neg ^ l ^ hi ^ ((l << 1) & neg));
            } else {
                U sign = y & 0x80808080;
                result[h] = ((y >> 2) & 0x3f3f3f3f) | ((sign >> 1) ^ l) | ((sign & ~(l << 1)) ^ hi);
            }
        }
        out[chunk] = result;
    }
}

template <int Block, bool Paired = false>
__global__ __launch_bounds__(256) void expand_rank(const U *body, const unsigned char *meta,
                                                   const U *dir, const U *table, const U *extra,
                                                   U mask, int per, Quad *out) {
    constexpr int span = 16384 / Block;
    int tid = threadIdx.x, row = tid % span;
    int side = __builtin_amdgcn_readfirstlane(tid / span);
    int tile = blockIdx.x;
    int g = tile * 256 + row * (Block / 64) + side;
    Quad data[4];
    recover_rank<Block, true>(body, meta, dir, table, extra, mask, per, g, row, side, data);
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
