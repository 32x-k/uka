#pragma once

// Fixed 6656-wide RMS pair. Every lane computes the two sums in the
// same index order as rmsnorm_add and rmsnorm_quantize.
__device__ __forceinline__ float pclq_rms_scale(float sum, float *scratch, float eps) {
    constexpr int cols = 6656;
    const int tid = threadIdx.x;
    scratch[tid] = sum;
    __syncthreads();
    if (tid < 32) {
        float s0 = scratch[tid] + scratch[tid + 128];
        float s1 = scratch[tid + 32] + scratch[tid + 160];
        float s2 = scratch[tid + 64] + scratch[tid + 192];
        float s3 = scratch[tid + 96] + scratch[tid + 224];
        sum = (s0 + s2) + (s1 + s3);
#pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1)
            sum += __shfl_down(sum, delta, 32);
        if (tid == 0) scratch[0] = sum;
    }
    __syncthreads();
    const float scale = rsqrtf(scratch[0] / static_cast<float>(cols) + eps);
    __syncthreads();
    return scale;
}

__global__ void pclq_residual_kernel(const float* __restrict__ x,
                                      const float* __restrict__ add_weight,
                                      const float* __restrict__ norm_weight,
                                      float* __restrict__ residual, float* __restrict__ next,
                                      float add_eps, float norm_eps) {
    constexpr int cols = 6656, n = cols / 256;
    const int tid = threadIdx.x;
    const int start = blockIdx.x * cols + tid;
    __shared__ float scratch[256];
    // Keep the current residual and post multiplier in registers. Reuse
    // the residual registers for the next normalization weights.
    float input[n], pending[n], w[n];
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < n; ++i) {
        const int off = start + i * 256;
        input[i] = x[off];
        pending[i] = residual[off];
        w[i] = 1.0f + add_weight[tid + i * 256];
        dot += input[i] * input[i];
    }
    const float scale = pclq_rms_scale(dot, scratch, add_eps);
    dot = 0.0f;
#pragma unroll
    for (int i = 0; i < n; ++i) {
        const int off = start + i * 256;
        const float value = pending[i] + input[i] * scale * w[i];
        input[i] = value;
        pending[i] = 1.0f + norm_weight[tid + i * 256];
        residual[off] = value;
        dot += value * value;
    }
    const float norm = pclq_rms_scale(dot, scratch, norm_eps);
#pragma unroll
    for (int i = 0; i < n; ++i) {
        next[start + i * 256] = input[i] * norm * pending[i];
    }
}

// The 128-wide PCLQ head has one nonempty value per lane in the
// 256-thread normalization. The initial +0 step is exact. Keep the 64,
// 32, 16, ..., 1 pairings, then rotate the two halves in registers.
template <bool Global>
__global__ void pclq_qk_kernel(float* __restrict__ q, float* __restrict__ k,
                                const float* __restrict__ v, int q_rows, int rows,
                                float eps, float q_scale, float theta, int64_t start_position,
                                const int64_t* position_dev, int ring,
                                uint16_t* __restrict__ k_cache, uint16_t* __restrict__ v_cache,
                                uint16_t* __restrict__ k_save, uint16_t* __restrict__ v_save) {
    const int id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (id >= q_rows + rows * 2) return;
    const bool query = id < q_rows;
    const int head = query ? id : id - q_rows;
    const int lane = threadIdx.x % 32;
    const int off = head * 128 + lane;
    float* src = query ? q : k;
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = src[off + i * 32];
    float sum = (x[0] * x[0] + x[2] * x[2]) + (x[1] * x[1] + x[3] * x[3]);
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) sum += __shfl_down(sum, stride, 32);
    const float scale = rsqrtf(__shfl(sum, 0, 32) / 128.0f + eps) * (query ? q_scale : 1.0f);
#pragma unroll
    for (float& value : x) value *= scale;
    if constexpr (!Global) {
        const int row = query ? head / 32 : head / 2;
        const int64_t position = (position_dev ? *position_dev : start_position) + row;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float exponent = static_cast<float>(lane + 32 * i) / 64.0f;
            const float angle = static_cast<float>(position) * expf(-exponent * logf(theta));
            const float c = cosf(angle), s = sinf(angle);
            const float a = x[i], b = x[i + 2];
            x[i] = a * c - b * s;
            x[i + 2] = b * c + a * s;
        }
        if (!query) {
            const int h = head % 2;
            const int64_t dst = (h * ring + position % ring) * 128 + lane;
            const int save = (h * rows + row) * 128 + lane;
            // One writer per slot. The staging and rollback
            // paths use [head][row][dim] for the pre-verification copy.
#pragma unroll
            for (int d = 0; d < 128; d += 32) {
                if (k_save) {
                    k_save[save + d] = k_cache[dst + d];
                    v_save[save + d] = v_cache[dst + d];
                }
                k_cache[dst + d] = f32_to_bf16_bits(x[d / 32]);
                v_cache[dst + d] = f32_to_bf16_bits(v[off + d]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) src[off + i * 32] = x[i];
}
