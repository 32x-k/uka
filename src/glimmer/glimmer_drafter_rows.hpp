#pragma once

// Transpose independent proposal rows in groups of U. A tile can then
// broadcast a group of activations to sixteen adjacent output channels.
template <int Rows, int U>
__global__ void pack_draft_rows(const float* __restrict__ x, float* __restrict__ packed, int cols) {
    const int j = threadIdx.x % 32, t = threadIdx.x / 32;
    const int col = blockIdx.x * 32 + j;
    packed[(col / U * Rows + t) * U + col % U] = x[t * cols + col];
}

// Eight threads for each original K lane. Each thread computes two
// output channels. Carry the original ordered 32-term dot and the
// subsequent per-step scale accumulation separately.
template <int Rows>
__global__ __launch_bounds__(256) void project_draft_rows(
    const uint8_t* __restrict__ packed, const uint16_t* __restrict__ scale,
    const uint16_t* __restrict__ offset, const float* __restrict__ x, int n, int k,
    float* __restrict__ output) {
    constexpr int U = Rows == 4 ? 4 : 1;
    constexpr int unroll = Rows == 4 ? 1 : 4;
    const int first = blockIdx.x * 16;
    const int klane = threadIdx.x / 8, r = threadIdx.x % 8;
    using Words = uint32_t __attribute__((ext_vector_type(4)));
    float total[Rows][2]{};
#pragma unroll 1
    for (int col = klane * 32; col < k; col += 1024) {
        Words weights[2];
        float steps[2], zeros[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int row = first + j * 8 + r;
            const int group = row * (k / 256) + col / 256;
            __builtin_memcpy(&weights[j], packed + (row * k + col) / 2, 16);
            steps[j] = f16_bits_to_float(scale[group]);
            zeros[j] = f16_bits_to_float(offset[group]);
        }
        float sums[Rows][2]{};
#pragma unroll unroll
        for (int i = 0; i < 32; i += U) {
            float tile[Rows][U];
#pragma unroll
            for (int t = 0; t < Rows; ++t)
                __builtin_memcpy(tile[t], x + (col + i) * Rows + t * U, U * sizeof(float));
#pragma unroll
            for (int m = 0; m < U; ++m) {
                const int at = i + m;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float value = float((weights[j][at / 8] >> (at % 8 * 4)) & 15);
                    const float w = value + zeros[j];
#pragma unroll
                    for (int t = 0; t < Rows; ++t) sums[t][j] += w * tile[t][m];
                }
            }
        }
#pragma unroll
        for (int t = 0; t < Rows; ++t)
#pragma unroll
            for (int j = 0; j < 2; ++j) total[t][j] += sums[t][j] * steps[j];
    }
    // Restore the old lane assignment before the FP32 reduction.
    __shared__ float values[Rows][2][32][8];
#pragma unroll
    for (int t = 0; t < Rows; ++t)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            values[t][j][klane][(r + klane) % 8] = total[t][j];
    __syncthreads();
    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
#pragma unroll
    for (int t = 0; t < Rows; ++t)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float sum = wave_sum(values[t][j][lane][(wave + lane) % 8]);
            if (lane == 0) output[t * n + first + j * 8 + wave] = sum;
        }
}
