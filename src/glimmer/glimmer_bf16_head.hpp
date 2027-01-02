#pragma once

// One wave visits the same 32 columns as the original BF16 head. A
// 256-column tile stores eight sign/mantissa bytes and eight exponent
// nibbles per lane. Code 15 escapes to an original, unmodified BF16 word.
// The last two words of each row's side table flag tiles with escapes.
namespace {
constexpr int kHeadCols = 6656;
constexpr int kHeadTiles = kHeadCols / 256;
constexpr int kHeadWords = 96 * kHeadTiles;
constexpr int kHeadSide = 32;
constexpr int kHeadBase = 111;
static_assert(kHeadTiles <= 32 && kHeadTiles * 256 == kHeadCols);

__global__ void encode_head(const uint16_t* __restrict__ w, uint32_t* __restrict__ codes,
                             uint16_t* __restrict__ side, uint32_t* overflow) {
    const int row = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    const uint32_t lower = (1u << lane) - 1;
    uint32_t next = 0, flags = 0;
    w += row * kHeadCols;
    codes += row * kHeadWords;
    side += row * kHeadSide;
    for (int tile = 0; tile < kHeadTiles; ++tile) {
        uint32_t bytes[2]{}, exponents = 0;
        const uint32_t start = next;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t v = w[tile * 256 + lane + j * 32];
            uint32_t e = ((v >> 7) & 255) - kHeadBase;
            uint32_t byte = (v & 127) | ((v >> 8) & 128);
            const uint32_t mask = static_cast<uint32_t>(__ballot(e >= 15));
            if (e >= 15) {
                const uint32_t index = next + __popc(mask & lower);
                if (index < kHeadSide - 2) side[index] = v;
                byte = index & 31;
                e = 15;
            }
            next += __popc(mask);
            bytes[j / 4] |= byte << (8 * (j % 4));
            exponents |= e << (4 * j);
        }
        if (next != start) flags |= 1u << tile;
        reinterpret_cast<uint2*>(codes)[lane] = uint2{bytes[0], bytes[1]};
        codes[64 + lane] = exponents;
        codes += 96;
    }
    if (lane == 0) {
        if (next > kHeadSide - 2) atomicOr(overflow, 1u);
        side[kHeadSide - 2] = static_cast<uint16_t>(flags);
        side[kHeadSide - 1] = static_cast<uint16_t>(flags >> 16);
    }
}

// Large verify blocks reuse each vector of eight activations for four
// vocabulary entries. Keep each lane's sequence of K values unchanged.
__global__ void head_fragments(const float* __restrict__ x, float* __restrict__ tmp) {
    const int lane = threadIdx.x % 32, i = threadIdx.x / 32;
    const int base = blockIdx.x * 256;
    tmp[base + lane * 8 + i] = x[base + i * 32 + lane];
}

template <int Rows, int Outputs, bool Packed>
__global__ __launch_bounds__(128) void shared_head(
    const uint32_t* __restrict__ words, const uint16_t* __restrict__ side,
    const float* __restrict__ x, int vocab, float* __restrict__ y) {
    const int lane = threadIdx.x % 32;
    const int row = (blockIdx.x * 4 + threadIdx.x / 32) * Outputs;
    x += blockIdx.y * Rows * kHeadCols;
    y += blockIdx.y * Rows * vocab;
    uint32_t extra[Outputs], flags[Outputs];
    float sum[Rows][Outputs]{};
#pragma unroll
    for (int o = 0; o < Outputs; ++o) {
        extra[o] = side[(row + o) * kHeadSide + lane];
        flags[o] = __shfl(extra[o], 30, 32) | (__shfl(extra[o], 31, 32) << 16);
    }
#pragma unroll 1
    for (int tile = 0; tile < kHeadTiles; ++tile) {
        float weights[Outputs][8];
#pragma unroll
        for (int o = 0; o < Outputs; ++o) {
            const uint32_t* src = words + (row + o) * kHeadWords + tile * 96;
            const uint2 sm = reinterpret_cast<const uint2*>(src)[lane];
            const uint32_t top = src[64 + lane];
            uint32_t raw[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t code = (top >> (4 * j)) & 15;
                const uint32_t byte = ((j < 4 ? sm.x : sm.y) >> (8 * (j % 4))) & 255;
                raw[j] = (byte & 127) | ((byte & 128) << 8) | ((kHeadBase + code) << 7);
            }
            if (flags[o] & (1u << tile)) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t v = raw[j];
                    const uint32_t escape = __shfl(extra[o], v & 31, 32);
                    if ((v & 0x7fff) >= (kHeadBase + 15) * 128) raw[j] = escape;
                }
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) weights[o][j] = __uint_as_float(raw[j] << 16);
        }
#pragma unroll
        for (int t = 0; t < Rows; ++t) {
            float a[8];
            const float* input = x + t * kHeadCols + tile * 256;
            if constexpr (Packed) {
                __builtin_memcpy(a, input + lane * 8, sizeof(a));
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) a[j] = input[j * 32 + lane];
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
#pragma unroll
                for (int o = 0; o < Outputs; ++o)
                    sum[t][o] = fmaf(weights[o][j], a[j], sum[t][o]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < Rows; ++t) {
#pragma unroll
        for (int o = 0; o < Outputs; ++o) {
            float acc = sum[t][o];
#pragma unroll
            for (int d = 16; d; d /= 2) acc += __shfl_down(acc, d, 32);
            if (!lane) y[t * vocab + row + o] = acc;
        }
    }
}

void packed_head(hipStream_t stream, MatrixView head, const float* x, int count, float* y,
                 float* tmp) {
    const auto* data = head.bf16_codes;
    const auto* side = reinterpret_cast<const uint16_t*>(data + head.rows * kHeadWords);
    auto launch = [&]<int Rows>() {
        constexpr bool pack = Rows >= 8;
        constexpr int outputs = pack ? 4 : 2;
        if constexpr (pack)
            head_fragments<<<Rows * kHeadTiles, 256, 0, stream>>>(x, tmp);
        const dim3 grid(head.rows / (4 * outputs), count / Rows);
        shared_head<Rows, outputs, pack><<<grid, 128, 0, stream>>>(
            data, side, pack ? tmp : x, static_cast<int>(head.rows), y);
    };
    switch (count) {
    case 2: return launch.operator()<2>();
    case 3: return launch.operator()<3>();
    case 4: return launch.operator()<4>();
    case 7: return launch.operator()<7>();
    case 8: if (tmp) return launch.operator()<8>(); break;
    case 15: if (tmp) return launch.operator()<15>(); break;
    case 16: if (tmp) return launch.operator()<16>(); break;
    }
    launch.operator()<1>();
}
} // namespace

bool detail::pack_bf16_head(const uint16_t* original, int rows, int cols, uint32_t*& packed,
                            size_t& bytes, std::string& error) {
    packed = nullptr;
    bytes = 0;
    if (cols != kHeadCols || rows <= 0 || rows % 16 ||
        rows > std::numeric_limits<int>::max() / kHeadCols)
        return true;
    const size_t words = size_t(rows) * kHeadWords;
    const size_t side_bytes = size_t(rows) * kHeadSide * sizeof(uint16_t);
    const size_t size = words * sizeof(uint32_t) + side_bytes;
    auto* buf = device_alloc<uint32_t>(size, error, "BF16 head codes");
    if (!buf) return false;
    auto* overflow = device_alloc<uint32_t>(sizeof(uint32_t), error, "BF16 head overflow");
    auto* side = reinterpret_cast<uint16_t*>(buf + words);
    if (!overflow || !hip_ok(hipMemset(overflow, 0, sizeof(uint32_t)), error, "BF16 overflow") ||
        !hip_ok(hipMemset(side, 0, side_bytes), error, "BF16 head side table")) {
        device_free(buf);
        device_free(overflow);
        return false;
    }
    encode_head<<<rows / 8, 256>>>(original, buf, side, overflow);
    uint32_t reject = 0;
    const bool ok = hip_ok(hipGetLastError(), error, "BF16 head packing") &&
                    hip_ok(hipMemcpy(&reject, overflow, sizeof(reject), hipMemcpyDeviceToHost),
                           error, "BF16 head check");
    device_free(overflow);
    if (!ok || reject) {
        device_free(buf);
        return ok;
    }
    packed = buf;
    bytes = size;
    return true;
}
