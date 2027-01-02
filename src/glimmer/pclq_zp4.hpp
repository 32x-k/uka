#pragma once
// UKA device layout for the KRT v5 ZP4 odd lattice. The disk cache is
// unchanged. Saturating to [-15,15] is exact only with the sparse tail.
// Apply a fixed-size XOR patch before INT32 dots, never an FP32 epilogue.
namespace zp4 {
__device__ __forceinline__ U patch_index(const U *directory, U g) {
    U mask = directory[2 * (g / 32)], lane = g % 32;
    U base = directory[2 * (g / 32) + 1];
    return (mask >> lane) & 1 ? base + __popc(mask & ((1u << lane) - 1)) : 0;
}

template <bool Scaled>
__device__ __forceinline__ void unpack(RowView view, U g, Quad (&data)[4]) {
    const auto *body = reinterpret_cast<const Quad *>(view.w);
    const auto *patch = reinterpret_cast<const Quad *>(view.e) + 4 * patch_index(view.m, g);
    // Identical instruction count for every lane. Index zero is a shared
    // all-zero patch. Each byte contains one low and one high nibble.
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        Quad raw = body[(g / 32 * 2 + c / 2) * 32 + g % 32];
        Quad fix = patch[c];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            U u = (raw[(c % 2) * 2 + k / 2] >> (4 * (k % 2))) & 0x0f0f0f0fu;
            U x = ((2 * u + 0x71717171u) ^ 0x80808080u) ^ fix[k];
            data[c][k] = Scaled ? ((x << 2) & 0xfcfcfcfcu) : x;
        }
    }
}

template <int Block, bool Pack>
__global__ void encode(const signed char *canonical, U *directory, U *body, U *patches) {
    constexpr U parts = Block / 64;
    U g = blockIdx.x * 256 + threadIdx.x;
    U i = (g / 32 / parts * 32 + g % 32) * parts + g / 32 % parts;
    const auto *x = canonical + i * 64;
    if constexpr (!Pack) {
        bool tail = false;
#pragma unroll
        for (int j = 0; j < 64; ++j)
            tail |= x[j] < -15 || x[j] > 15;
        U mask = U(__ballot(tail));
        if (!(g % 32))
            directory[2 * (g / 32)] = mask;
    } else {
        U patch = patch_index(directory, g);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            U packed = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                int w = x[j * 8 + k];
                int u = (min(15, max(-15, w)) + 15) / 2;
                packed |= U(u) << ((k % 4) * 8 + (k / 4) * 4);
                if (patch)
                    reinterpret_cast<unsigned char *>(patches)[patch * 64 + j * 8 + k] =
                        static_cast<unsigned char>(w ^ (2 * u - 15));
            }
            body[((g / 32 * 2 + j / 4) * 32 + g % 32) * 4 + j % 4] = packed;
        }
    }
}
} // namespace zp4
