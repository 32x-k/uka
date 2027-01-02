#pragma once

// Match the FP32 store and later FP16 conversion in the original epilogue.
// Folding them into v_fma_mixlo_f16 changes ties near a half-way value.
template <bool Down>
__device__ __forceinline__ float gated_half(float x, float other) {
    float val = Down ? (x / (1.0f + expf(-x))) * other
                     : x * (1.0f / (1.0f + expf(-other)));
    asm volatile("" : "+v"(val));
    return float(_Float16(val));
}

// Finish both rotations in one block. A wave owns up to four independent
// 128-element transforms. Only the intermediate transpose needs LDS.
// Rows == 0 selects one matrix with gridDim.x independent rows. Other
// instantiations process several matrices sharing the same input.
template <int Block, int Rows, bool Attention>
__global__ __launch_bounds__(Rows ? (Attention ? 1024 : 832) : (Attention ? 256 : 416))
void rotate_pair(const U *a0, const U *a1, const U *a2, const U *a3, const float *x,
                 const float *gate, signed char *q, float *sc) {
    constexpr int k = Attention ? 4096 : 6656;
    constexpr int blocks = k / 128;
    constexpr int waves = Rows ? (Attention ? 32 : 26) : (Attention ? 8 : 13);
    constexpr int stride = Attention || !Rows ? 129 : 132;
    __shared__ float tmp[blocks * stride];
    const int lane = threadIdx.x % 32;
    const int row = blockIdx.x;
    const U *a = a0;
    if constexpr (Rows && !Attention) {
        // Grouped decode shares x across matrices with different signs and scales.
        const int which = row / Rows;
        a = which == 0 ? a0 : which == 1 ? a1 : which == 2 ? a2 : a3;
        x += (row % Rows) * k;
    } else {
        x += row * k;
    }
#pragma unroll
    for (int u = 0; u < blocks / waves; ++u) {
        const int block = threadIdx.x / 32 + u * waves;
        float values[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = block * 128 + lane + 32 * i;
            const float val = Attention ? gated_half<false>(x[j], gate[row * k + j])
                                        : float(_Float16(x[j]));
            values[i] = val * scale_at<true>(a, 18, j);
        }
        transform128<32>(values, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i)
            tmp[block * stride + lane + 32 * i] = values[i];
    }
    __syncthreads();
#pragma unroll
    for (int u = 0; u < blocks / waves; ++u) {
        const int block = threadIdx.x / 32 + u * waves;
        float values[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int j = block * 128 + lane + 32 * i;
            values[i] = tmp[j % blocks * stride + j / blocks] * sign_at<true>(a, j);
        }
        transform128<32>(values, lane);
        write_quant<Block, 32>(values, block, lane, q + row * k, sc + row * (k / Block));
    }
}

// Down has 156 transforms. Its transpose does not fit in LDS, so
// combine SwiGLU with only the first pass.
__global__ void rotate_down(const U *a, const float *x, const float *up, float *tmp) {
    const int lane = threadIdx.x % 32;
    const int block = blockIdx.x * 4 + threadIdx.x / 32;
    const int off = blockIdx.y * 19968;
    float values[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int j = block * 128 + lane + 32 * i;
        values[i] = gated_half<true>(x[off + j], up[off + j]) * scale_at<true>(a, 18, j);
    }
    transform128<32>(values, lane);
#pragma unroll
    for (int i = 0; i < 4; ++i)
        tmp[off + block * 128 + lane + 32 * i] = values[i];
}
