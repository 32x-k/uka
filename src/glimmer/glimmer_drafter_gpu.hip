// HIP implementation of the DFlash-2 drafter for Muse Glimmer 1.5 30B.
//
// The drafter is a 5-layer, 6656-hidden trunk that consumes the target's
// residual-stream taps (layers 1/13/25/37/49), predicts a block of up to 16
// tokens with a non-causal attention mask, and re-ranks the target head's logits
// with a low-rank candidate selector (predecessor/successor BF16 codebooks).
//
// Numerics follow the CPU reference in glimmer_drafter.cpp:
//   * W4A16 projections: weight = (code + offset) * scale with FP32 activations
//     (the drafter never quantizes its activations, unlike the target's W4A8),
//   * centered RMSNorm on the hidden state, head-wise RMSNorm on Q/K with eps
//     1e-6, half-split NeoX RoPE at theta 500000,
//   * dynamic convolution with kernel 2 / group 16, coefficients projected from
//     the pre-projection input and shared by both convolution sides,
//   * BF16 KV cache indexed linearly by position.

#include "uka/glimmer_drafter_gpu.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace uka::glimmer::gpu {
namespace {

constexpr int kLanes = 32;
constexpr int kNormThreads = 128;
constexpr float kHeadNormEps = 1e-6f;

__device__ __forceinline__ float f16_bits_to_float(uint16_t bits) {
    return __half2float(*reinterpret_cast<__half*>(&bits));
}

__device__ __forceinline__ float bf16_bits_to_float(uint16_t bits) {
    const uint32_t wide = static_cast<uint32_t>(bits) << 16;
    return __uint_as_float(wide);
}

__device__ __forceinline__ uint16_t float_to_bf16_bits(float value) {
    const uint32_t wide = __float_as_uint(value);
    const uint32_t rounded = wide + 0x7fffu + ((wide >> 16) & 1u);
    return static_cast<uint16_t>(rounded >> 16);
}

__device__ __forceinline__ float wave_sum(float value) {
    for (int offset = kLanes / 2; offset > 0; offset >>= 1) {
        value += __shfl_down(value, offset);
    }
    return __shfl(value, 0, kLanes);
}

// ---------------------------------------------------------------------------
// W4A16: out[t][n] = sum_c ((code + offset[n][g]) * scale[n][g]) * x[t][c]
//
// One wave per output row. Each lane consumes 16 packed bytes (32 columns) per
// step, so a step covers 1024 columns: the drafter only ever projects a block of
// at most 16 rows, and a byte-per-lane loop would be load-instruction bound.
// 32 columns never cross a 256-column group, so one scale/offset pair applies.
// ---------------------------------------------------------------------------
constexpr int kPackedBytesPerStep = 16;
constexpr int kColumnsPerStep = kPackedBytesPerStep * 2;
// Output rows per wave. A single row per wave would re-read the whole x vector
// once per output row, which is what dominates this kernel (the drafter projects
// at most 16 rows and the packed weights are only re-read per token, not per
// row). Four rows share one x chunk held in registers.
constexpr int kRowsPerWave = 4;

__global__ void w4a16_gemv_kernel(const uint8_t* __restrict__ packed,
                                  const uint16_t* __restrict__ scale,
                                  const uint16_t* __restrict__ offset,
                                  const float* __restrict__ x, int64_t rows, int64_t cols,
                                  int64_t tokens, float* __restrict__ out) {
    const int64_t first = blockIdx.x * kRowsPerWave;
    const int lane = static_cast<int>(threadIdx.x);
    const int64_t groups = cols / 256;
    const int64_t bytes = cols / 2;
    const int64_t count = rows - first < kRowsPerWave ? rows - first : kRowsPerWave;
    for (int64_t t = 0; t < tokens; ++t) {
        const float* src = x + t * cols;
        float acc[kRowsPerWave];
        for (int r = 0; r < kRowsPerWave; ++r) acc[r] = 0.0f;
        for (int64_t base = lane * kPackedBytesPerStep; base < bytes;
             base += kLanes * kPackedBytesPerStep) {
            const int64_t col = base * 2;
            const int64_t g = col / 256;
            float xs[kColumnsPerStep];
            for (int j = 0; j < kColumnsPerStep; ++j) xs[j] = src[col + j];
            for (int64_t r = 0; r < count; ++r) {
                const uint8_t* row = packed + (first + r) * bytes;
                const uint16_t* srow = scale + (first + r) * groups;
                const uint16_t* orow = offset + (first + r) * groups;
                const float s = f16_bits_to_float(srow[g]);
                const float o = f16_bits_to_float(orow[g]);
                uint8_t raw[kPackedBytesPerStep];
                *reinterpret_cast<uint4*>(raw) = *reinterpret_cast<const uint4*>(row + base);
                float sum = 0.0f;
                for (int j = 0; j < kColumnsPerStep; ++j) {
                    const uint8_t byte = raw[j / 2];
                    const float code = (j & 1) == 0 ? static_cast<float>(byte & 0x0f)
                                                    : static_cast<float>(byte >> 4);
                    sum += (code + o) * xs[j];
                }
                acc[r] += sum * s;
            }
        }
        for (int r = 0; r < kRowsPerWave; ++r) {
            const float total = wave_sum(acc[r]);
            if (lane == 0 && r < count) out[t * rows + first + r] = total;
        }
    }
}

// Block form of the same projection: the drafter proposes a block of up to 16
// rows at once, and the wave-per-row kernel above re-reads the packed weights
// once per row. Here a wave reads a 16-byte chunk of the packed row once and
// keeps one accumulator per block row, so the weights stream exactly once per
// pass. The per (row, chunk, row-of-block) arithmetic is unchanged: the chunk
// sums are taken in the same column order and scaled by the group scale
// afterwards, so this form is bit-identical to the single-token kernel.
// Output rows per wave in the block form: the block-row accumulators compete
// with the 32 dequantised codes for registers, so keep this small.
constexpr int kBlockRowsPerWave = 1;

template <int MT, int RPW>
__global__ void w4a16_gemm_kernel(const uint8_t* __restrict__ packed,
                                  const uint16_t* __restrict__ scale,
                                  const uint16_t* __restrict__ offset, const float* __restrict__ x,
                                  int64_t rows, int64_t cols, int64_t tokens,
                                  float* __restrict__ out) {
    const int64_t first = static_cast<int64_t>(blockIdx.x) * RPW;
    const int lane = static_cast<int>(threadIdx.x);
    const int64_t groups = cols / 256;
    const int64_t bytes = cols / 2;
    const int count = rows - first < RPW ? static_cast<int>(rows - first) : RPW;

    float acc[RPW][MT];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
#pragma unroll
        for (int t = 0; t < MT; ++t) acc[r][t] = 0.0f;
    }

    for (int64_t base = static_cast<int64_t>(lane) * kPackedBytesPerStep; base < bytes;
         base += kLanes * kPackedBytesPerStep) {
        const int64_t col = base * 2;
        const int64_t g = col / 256;
        float code[RPW][kColumnsPerStep];
        float chunk_scale[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            chunk_scale[r] = 0.0f;
            if (r >= count) break;
            const uint8_t* row = packed + (first + r) * bytes;
            const float s = f16_bits_to_float(scale[(first + r) * groups + g]);
            const float o = f16_bits_to_float(offset[(first + r) * groups + g]);
            chunk_scale[r] = s;
            uint8_t raw[kPackedBytesPerStep];
            *reinterpret_cast<uint4*>(raw) = *reinterpret_cast<const uint4*>(row + base);
#pragma unroll
            for (int j = 0; j < kColumnsPerStep; ++j) {
                const uint8_t byte = raw[j / 2];
                const float value = (j & 1) == 0 ? static_cast<float>(byte & 0x0f)
                                                 : static_cast<float>(byte >> 4);
                code[r][j] = value + o;
            }
        }
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t >= tokens) break;
            const float* src = x + static_cast<int64_t>(t) * cols + col;
            float xs[kColumnsPerStep];
#pragma unroll
            for (int j = 0; j < kColumnsPerStep; ++j) xs[j] = src[j];
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                if (r >= count) break;
                float sum = 0.0f;
#pragma unroll
                for (int j = 0; j < kColumnsPerStep; ++j) sum += code[r][j] * xs[j];
                acc[r][t] += sum * chunk_scale[r];
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        if (r >= count) break;
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t >= tokens) break;
            const float total = wave_sum(acc[r][t]);
            if (lane == 0) out[static_cast<int64_t>(t) * rows + first + r] = total;
        }
    }
}

// Scalar fallback for widths whose packed row is not a multiple of 16 bytes.
__global__ void w4a16_gemv_scalar_kernel(const uint8_t* __restrict__ packed,
                                         const uint16_t* __restrict__ scale,
                                         const uint16_t* __restrict__ offset,
                                         const float* __restrict__ x, int64_t rows, int64_t cols,
                                         int64_t tokens, float* __restrict__ out) {
    const int64_t n = blockIdx.x;
    const int lane = static_cast<int>(threadIdx.x);
    const int64_t groups = cols / 256;
    const uint8_t* row = packed + n * (cols / 2);
    const uint16_t* srow = scale + n * groups;
    const uint16_t* orow = offset + n * groups;
    for (int64_t t = 0; t < tokens; ++t) {
        const float* src = x + t * cols;
        float acc = 0.0f;
        for (int64_t c = lane; c < cols; c += kLanes) {
            const uint8_t byte = row[c / 2];
            const float code = (c & 1) == 0 ? static_cast<float>(byte & 0x0f)
                                            : static_cast<float>(byte >> 4);
            const int64_t g = c / 256;
            acc += (code + f16_bits_to_float(orow[g])) * f16_bits_to_float(srow[g]) * src[c];
        }
        acc = wave_sum(acc);
        if (lane == 0) out[t * rows + n] = acc;
    }
}

// ---------------------------------------------------------------------------
// BF16 matmul (selector projection, convolution kernel projection)
// ---------------------------------------------------------------------------
// One wave per output row, 8 BF16 values (16 bytes) per lane per step.
__global__ void bf16_gemv_kernel(const uint16_t* __restrict__ weights,
                                 const float* __restrict__ x, int64_t width, int64_t tokens,
                                 float* __restrict__ out) {
    const int64_t n = blockIdx.x;
    const int lane = static_cast<int>(threadIdx.x);
    const uint16_t* row = weights + n * width;
    constexpr int kPerStep = 8;
    for (int64_t t = 0; t < tokens; ++t) {
        const float* src = x + t * width;
        float acc = 0.0f;
        for (int64_t c = lane * kPerStep; c < width; c += kLanes * kPerStep) {
            uint16_t raw[kPerStep];
            *reinterpret_cast<uint4*>(raw) = *reinterpret_cast<const uint4*>(row + c);
            for (int j = 0; j < kPerStep; ++j) acc += bf16_bits_to_float(raw[j]) * src[c + j];
        }
        acc = wave_sum(acc);
        if (lane == 0) out[t * gridDim.x + n] = acc;
    }
}

// Scalar fallback for widths whose BF16 row is not a multiple of 16 bytes.
__global__ void bf16_gemv_scalar_kernel(const uint16_t* __restrict__ weights,
                                        const float* __restrict__ x, int64_t width,
                                        int64_t tokens, float* __restrict__ out) {
    const int64_t n = blockIdx.x;
    const int lane = static_cast<int>(threadIdx.x);
    const uint16_t* row = weights + n * width;
    for (int64_t t = 0; t < tokens; ++t) {
        const float* src = x + t * width;
        float acc = 0.0f;
        for (int64_t c = lane; c < width; c += kLanes) {
            acc += bf16_bits_to_float(row[c]) * src[c];
        }
        acc = wave_sum(acc);
        if (lane == 0) out[t * gridDim.x + n] = acc;
    }
}

// ---------------------------------------------------------------------------
// Centered RMSNorm (out = x * rsqrt(mean(x^2) + eps) * weight)
// ---------------------------------------------------------------------------
__global__ void rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ weight,
                               int cols, float eps, float* __restrict__ out) {
    const int64_t row = blockIdx.x;
    const float* src = x + row * cols;
    float* dst = out + row * cols;
    double sum = 0.0;
    for (int c = static_cast<int>(threadIdx.x); c < cols; c += static_cast<int>(blockDim.x)) {
        const double v = static_cast<double>(src[c]);
        sum += v * v;
    }
    __shared__ double shared[kNormThreads];
    shared[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = kNormThreads / 2; stride > 0; stride >>= 1) {
        if (static_cast<int>(threadIdx.x) < stride) shared[threadIdx.x] += shared[threadIdx.x + stride];
        __syncthreads();
    }
    const float inv = static_cast<float>(1.0 / std::sqrt(shared[0] / static_cast<double>(cols) +
                                                         static_cast<double>(eps)));
    for (int c = static_cast<int>(threadIdx.x); c < cols; c += static_cast<int>(blockDim.x)) {
        dst[c] = src[c] * inv * weight[c];
    }
}

// Head-wise RMSNorm over [rows * heads][head_dim].
__global__ void head_rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ weight,
                                    int head_dim, float eps, float* __restrict__ out) {
    const int64_t head = blockIdx.x;
    const float* src = x + head * head_dim;
    float* dst = out + head * head_dim;
    double sum = 0.0;
    for (int c = static_cast<int>(threadIdx.x); c < head_dim; c += static_cast<int>(blockDim.x)) {
        const double v = static_cast<double>(src[c]);
        sum += v * v;
    }
    __shared__ double shared[kNormThreads];
    shared[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = kNormThreads / 2; stride > 0; stride >>= 1) {
        if (static_cast<int>(threadIdx.x) < stride) shared[threadIdx.x] += shared[threadIdx.x + stride];
        __syncthreads();
    }
    const float inv = static_cast<float>(1.0 / std::sqrt(shared[0] / static_cast<double>(head_dim) +
                                                         static_cast<double>(eps)));
    for (int c = static_cast<int>(threadIdx.x); c < head_dim; c += static_cast<int>(blockDim.x)) {
        dst[c] = src[c] * inv * weight[c];
    }
}

// Half-split NeoX RoPE, matching glimmer_apply_rope / drafter_rope_neox.
__global__ void rope_kernel(float* __restrict__ values, int heads, int head_dim,
                            int64_t start_position, float theta) {
    const int64_t row = blockIdx.x;
    const int head = blockIdx.y;
    const int64_t position = start_position + row;
    float* base = values + (row * heads + head) * head_dim;
    for (int i = static_cast<int>(threadIdx.x); i < head_dim / 2; i += static_cast<int>(blockDim.x)) {
        const double exponent = 2.0 * static_cast<double>(i) / static_cast<double>(head_dim);
        const double angle = static_cast<double>(position) /
                             std::pow(static_cast<double>(theta), exponent);
        const float c = static_cast<float>(std::cos(angle));
        const float s = static_cast<float>(std::sin(angle));
        const float a = base[i];
        const float b = base[i + head_dim / 2];
        base[i] = a * c - b * s;
        base[i + head_dim / 2] = a * s + b * c;
    }
}

// Dynamic convolution: out[r][ch] = sum_{t <= min(r, kernel-1)}
//   (base[kk][ch] + coeff[(r * 2 * kernel + kk) * groups + ch / group]) * in[r - t][ch]
// with kk = side * kernel + t. Both convolution sides share one coefficient block
// per row, exactly as the reference projects it once from the pre-projection input.
__global__ void conv_kernel(const float* __restrict__ in, const uint16_t* __restrict__ base,
                            const float* __restrict__ coeff, int width, int kernel, int group,
                            int side, float* __restrict__ out) {
    const int r = static_cast<int>(blockIdx.x);
    const int groups = width / group;
    for (int ch = static_cast<int>(threadIdx.x) + static_cast<int>(blockIdx.y) * blockDim.x;
         ch < width;
         ch += static_cast<int>(blockDim.x) * static_cast<int>(gridDim.y)) {
        const int g = ch / group;
        double acc = 0.0;
        for (int t = 0; t < kernel && t <= r; ++t) {
            const int kk = side * kernel + t;
            const float w = bf16_bits_to_float(base[kk * width + ch]) +
                            coeff[(r * 2 * kernel + kk) * groups + g];
            acc += static_cast<double>(w) * static_cast<double>(in[(r - t) * width + ch]);
        }
        out[r * width + ch] = static_cast<float>(acc);
    }
}

// Store [rows][kv_width] float K/V into the BF16 cache at [position][kv_heads][head_dim].
__global__ void store_kv_kernel(uint16_t* __restrict__ k_cache, uint16_t* __restrict__ v_cache,
                                const float* __restrict__ k, const float* __restrict__ v,
                                int64_t start_position, int width) {
    const int r = static_cast<int>(blockIdx.x);
    const int64_t position = start_position + r;
    for (int c = static_cast<int>(threadIdx.x); c < width; c += static_cast<int>(blockDim.x)) {
        k_cache[position * width + c] = float_to_bf16_bits(k[r * width + c]);
        v_cache[position * width + c] = float_to_bf16_bits(v[r * width + c]);
    }
}

// Non-causal block attention over [first, last_key]. One block per (row, head).
__global__ void attention_kernel(const float* __restrict__ q, const uint16_t* __restrict__ k_cache,
                                 const uint16_t* __restrict__ v_cache, int heads, int kv_heads,
                                 int head_dim, int64_t position, int64_t last_key, int64_t window,
                                 float* __restrict__ out) {
    const int r = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int64_t p = position + r;
    const int64_t first = p - window + 1 > 0 ? p - window + 1 : 0;
    const int64_t count = last_key - first + 1;
    const int group = heads / kv_heads;
    const int kvh = h / group;
    const int64_t width = static_cast<int64_t>(kv_heads) * head_dim;
    const float* qh = q + (static_cast<int64_t>(r) * heads + h) * head_dim;
    const float scale = rsqrtf(static_cast<float>(head_dim));

    extern __shared__ float scores[];
    float local_max = -INFINITY;
    for (int64_t k = static_cast<int64_t>(threadIdx.x); k < count;
         k += static_cast<int64_t>(blockDim.x)) {
        const uint16_t* kh = k_cache + (first + k) * width + static_cast<int64_t>(kvh) * head_dim;
        float acc = 0.0f;
        for (int i = 0; i < head_dim; ++i) acc += qh[i] * bf16_bits_to_float(kh[i]);
        const float score = acc * scale;
        scores[k] = score;
        local_max = fmaxf(local_max, score);
    }
    __shared__ float shared_max[kNormThreads];
    shared_max[threadIdx.x] = local_max;
    __syncthreads();
    for (int stride = kNormThreads / 2; stride > 0; stride >>= 1) {
        if (static_cast<int>(threadIdx.x) < stride) {
            shared_max[threadIdx.x] = fmaxf(shared_max[threadIdx.x], shared_max[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    const float max_score = shared_max[0];
    __syncthreads();
    float local_sum = 0.0f;
    for (int64_t k = static_cast<int64_t>(threadIdx.x); k < count;
         k += static_cast<int64_t>(blockDim.x)) {
        const float e = expf(scores[k] - max_score);
        scores[k] = e;
        local_sum += e;
    }
    __shared__ float shared_sum[kNormThreads];
    shared_sum[threadIdx.x] = local_sum;
    __syncthreads();
    for (int stride = kNormThreads / 2; stride > 0; stride >>= 1) {
        if (static_cast<int>(threadIdx.x) < stride) shared_sum[threadIdx.x] += shared_sum[threadIdx.x + stride];
        __syncthreads();
    }
    const float inv_sum = 1.0f / shared_sum[0];
    __syncthreads();
    for (int i = static_cast<int>(threadIdx.x); i < head_dim; i += static_cast<int>(blockDim.x)) {
        float acc = 0.0f;
        for (int64_t k = 0; k < count; ++k) {
            const uint16_t* vh = v_cache + (first + k) * width + static_cast<int64_t>(kvh) * head_dim;
            acc += scores[k] * inv_sum * bf16_bits_to_float(vh[i]);
        }
        out[(static_cast<int64_t>(r) * heads + h) * head_dim + i] = acc;
    }
}

__global__ void swiglu_kernel(float* __restrict__ gate, const float* __restrict__ up, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    gate[i] = (g / (1.0f + __expf(-g))) * up[i];
}

__global__ void add_kernel(float* __restrict__ dst, const float* __restrict__ src, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] += src[i];
}

// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------
bool hip_ok(hipError_t code, std::string& error, const char* what) {
    if (code == hipSuccess) return true;
    error = std::string(what) + ": " + hipGetErrorString(code);
    return false;
}

void* device_alloc(size_t bytes, std::string& error, const char* what) {
    void* ptr = nullptr;
    if (bytes == 0) return nullptr;
    if (!hip_ok(hipMalloc(&ptr, bytes), error, what)) return nullptr;
    return ptr;
}

template <typename T>
T* device_alloc(size_t bytes, std::string& error, const char* what) {
    return static_cast<T*>(device_alloc(bytes, error, what));
}

template <typename T>
void device_free(T*& ptr) {
    if (ptr != nullptr) (void)hipFree(static_cast<void*>(ptr));
    ptr = nullptr;
}

int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }

struct DeviceMatrix {
    int64_t rows = 0;
    int64_t cols = 0;
    uint8_t* packed = nullptr;
    uint16_t* scale = nullptr;
    uint16_t* offset = nullptr;
    void release() {
        device_free(packed);
        device_free(scale);
        device_free(offset);
    }
};

bool upload_matrix(DeviceMatrix& dst, const FractionalMatrix& src, std::string& error) {
    dst.rows = src.rows;
    dst.cols = src.cols;
    dst.packed = device_alloc<uint8_t>(src.packed.size(), error, "drafter packed");
    dst.scale = device_alloc<uint16_t>(src.scale_bits.size() * sizeof(uint16_t), error,
                                       "drafter scale");
    dst.offset = device_alloc<uint16_t>(src.offset_bits.size() * sizeof(uint16_t), error,
                                        "drafter offset");
    if (dst.packed == nullptr || dst.scale == nullptr || dst.offset == nullptr) return false;
    return hip_ok(hipMemcpy(dst.packed, src.packed.data(), src.packed.size(),
                            hipMemcpyHostToDevice),
                  error, "upload drafter packed") &&
           hip_ok(hipMemcpy(dst.scale, src.scale_bits.data(),
                            src.scale_bits.size() * sizeof(uint16_t), hipMemcpyHostToDevice),
                  error, "upload drafter scale") &&
           hip_ok(hipMemcpy(dst.offset, src.offset_bits.data(),
                            src.offset_bits.size() * sizeof(uint16_t), hipMemcpyHostToDevice),
                  error, "upload drafter offset");
}

bool upload_bits(uint16_t*& dst, std::span<const uint16_t> src, std::string& error,
                 const char* what) {
    dst = device_alloc<uint16_t>(src.size_bytes(), error, what);
    if (dst == nullptr) return false;
    return hip_ok(hipMemcpy(dst, src.data(), src.size_bytes(), hipMemcpyHostToDevice), error, what);
}

bool upload_floats(float*& dst, std::span<const float> src, std::string& error, const char* what) {
    dst = device_alloc<float>(src.size_bytes(), error, what);
    if (dst == nullptr) return false;
    return hip_ok(hipMemcpy(dst, src.data(), src.size_bytes(), hipMemcpyHostToDevice), error, what);
}

} // namespace

// ---------------------------------------------------------------------------
// Device weights
// ---------------------------------------------------------------------------
struct DeviceConv {
    uint16_t* base = nullptr;
    uint16_t* projection = nullptr; // BF16 [dynamic][hidden]

    void release() {
        device_free(base);
        device_free(projection);
    }
};

struct DeviceLayer {
    DeviceConv attention_conv;
    DeviceConv mlp_conv;
    float* input_norm = nullptr;
    float* post_attention_norm = nullptr;
    float* q_norm = nullptr;
    float* k_norm = nullptr;
    DeviceMatrix q_proj;
    DeviceMatrix k_proj;
    DeviceMatrix v_proj;
    DeviceMatrix o_proj;
    DeviceMatrix gate_proj;
    DeviceMatrix up_proj;
    DeviceMatrix down_proj;

    void release() {
        attention_conv.release();
        mlp_conv.release();
        device_free(input_norm);
        device_free(post_attention_norm);
        device_free(q_norm);
        device_free(k_norm);
        q_proj.release();
        k_proj.release();
        v_proj.release();
        o_proj.release();
        gate_proj.release();
        up_proj.release();
        down_proj.release();
    }
};

struct Drafter {
    DrafterConfig config;
    DeviceMatrix fc;
    float* hidden_norm = nullptr;
    float* output_norm = nullptr;
    uint16_t* selector_hidden = nullptr;
    uint16_t* predecessor = nullptr;
    uint16_t* successor = nullptr;
    std::vector<DeviceLayer> layers;

    // Kept for the host-side selector walk.
    const DrafterWeights* host = nullptr;

    // Scratch (rows <= block_size).
    int64_t max_rows = 0;
    float* fused = nullptr;
    float* normed = nullptr;
    float* coeff = nullptr;
    float* conv = nullptr;
    float* q = nullptr;
    float* k = nullptr;
    float* v = nullptr;
    float* attention = nullptr;
    float* branch = nullptr;
    float* gate = nullptr;
    float* up = nullptr;
    float* hidden = nullptr;
    float* selector = nullptr;
    float* logits = nullptr;
    int32_t* block_tokens = nullptr;
    size_t bytes = 0;
};

struct DrafterCacheLayer {
    uint16_t* k = nullptr;
    uint16_t* v = nullptr;
};

struct DrafterCache {
    DrafterConfig config;
    int64_t capacity = 0;
    int64_t length = 0;
    std::vector<DrafterCacheLayer> layers;
    size_t bytes = 0;
};

namespace {

void release_scratch(Drafter& drafter) {
    device_free(drafter.fused);
    device_free(drafter.normed);
    device_free(drafter.coeff);
    device_free(drafter.conv);
    device_free(drafter.q);
    device_free(drafter.k);
    device_free(drafter.v);
    device_free(drafter.attention);
    device_free(drafter.branch);
    device_free(drafter.gate);
    device_free(drafter.up);
    device_free(drafter.hidden);
    device_free(drafter.selector);
    device_free(drafter.logits);
    device_free(drafter.block_tokens);
    drafter.max_rows = 0;
}

bool ensure_scratch(Drafter& drafter, int64_t rows, std::string& error) {
    if (rows <= drafter.max_rows) return true;
    release_scratch(drafter);
    const DrafterConfig& c = drafter.config;
    const size_t r = static_cast<size_t>(rows);
    auto alloc = [&](float** dst, size_t count, const char* what) {
        *dst = device_alloc<float>(count * sizeof(float), error, what);
        return *dst != nullptr;
    };
    if (!alloc(&drafter.fused, r * c.hidden, "drafter fused") ||
        !alloc(&drafter.normed, r * c.hidden, "drafter normed") ||
        !alloc(&drafter.coeff, r * c.dynamic_width(), "drafter coeff") ||
        !alloc(&drafter.conv, r * c.hidden, "drafter conv") ||
        !alloc(&drafter.q, r * c.attn_width(), "drafter q") ||
        !alloc(&drafter.k, r * c.kv_width(), "drafter k") ||
        !alloc(&drafter.v, r * c.kv_width(), "drafter v") ||
        !alloc(&drafter.attention, r * c.attn_width(), "drafter attention") ||
        !alloc(&drafter.branch, r * c.hidden, "drafter branch") ||
        !alloc(&drafter.gate, r * c.intermediate, "drafter gate") ||
        !alloc(&drafter.up, r * c.intermediate, "drafter up") ||
        !alloc(&drafter.hidden, r * c.hidden, "drafter hidden") ||
        !alloc(&drafter.selector, r * c.selector_rank, "drafter selector") ||
        !alloc(&drafter.logits, r * c.vocab, "drafter logits")) {
        release_scratch(drafter);
        return false;
    }
    drafter.block_tokens = device_alloc<int32_t>(r * sizeof(int32_t), error, "drafter tokens");
    if (drafter.block_tokens == nullptr) {
        release_scratch(drafter);
        return false;
    }
    drafter.max_rows = rows;
    return true;
}

// Runs the projection with the GEMV kernel (the drafter only ever projects a
// block of at most block_size rows, so the wave-per-row form is competitive).
void project_view(hipStream_t stream, const MatrixView& matrix, const float* x, int64_t tokens,
                  float* out) {
    const bool vectorised = (matrix.cols / 2) % kPackedBytesPerStep == 0;
    if (vectorised) {
        // A block of rows costs one weight pass in the block form and one pass
        // per row in the wave-per-row form, so use the block form for the widths
        // the drafter actually proposes.
        const int64_t waves = (matrix.rows + kRowsPerWave - 1) / kRowsPerWave;
        auto block_form = [&](auto tag_mt, auto tag_rpw) {
            constexpr int mt = decltype(tag_mt)::value;
            constexpr int rpw = decltype(tag_rpw)::value;
            const int64_t blocks = (matrix.rows + rpw - 1) / rpw;
            w4a16_gemm_kernel<mt, rpw><<<static_cast<unsigned>(blocks), kLanes, 0, stream>>>(
                static_cast<const uint8_t*>(matrix.packed),
                static_cast<const uint16_t*>(matrix.scale),
                static_cast<const uint16_t*>(matrix.offset), x, matrix.rows, matrix.cols, tokens,
                out);
        };
        auto with_rows = [&](auto tag_mt) {
            block_form(tag_mt, std::integral_constant<int, kBlockRowsPerWave>{});
        };
        if (tokens == 16) with_rows(std::integral_constant<int, 16>{});
        else if (tokens == 8) with_rows(std::integral_constant<int, 8>{});
        else if (tokens == 4) with_rows(std::integral_constant<int, 4>{});
        else if (tokens == 2) with_rows(std::integral_constant<int, 2>{});
        else w4a16_gemv_kernel<<<static_cast<unsigned>(waves), kLanes, 0, stream>>>(
            static_cast<const uint8_t*>(matrix.packed),
            static_cast<const uint16_t*>(matrix.scale),
            static_cast<const uint16_t*>(matrix.offset), x, matrix.rows, matrix.cols, tokens, out);
    } else {
        w4a16_gemv_scalar_kernel<<<static_cast<unsigned>(matrix.rows), kLanes, 0, stream>>>(
            static_cast<const uint8_t*>(matrix.packed),
            static_cast<const uint16_t*>(matrix.scale),
            static_cast<const uint16_t*>(matrix.offset), x, matrix.rows, matrix.cols, tokens, out);
    }
}

void project(hipStream_t stream, const DeviceMatrix& matrix, const float* x, int64_t tokens,
             float* out) {
    project_view(stream,
                 MatrixView{matrix.rows, matrix.cols, matrix.packed, matrix.scale, matrix.offset},
                 x, tokens, out);
}

void project_bf16(hipStream_t stream, const uint16_t* weights, int64_t outputs, int64_t width,
                  const float* x, int64_t tokens, float* out) {
    if (width % 8 == 0) {
        bf16_gemv_kernel<<<static_cast<unsigned>(outputs), kLanes, 0, stream>>>(weights, x, width,
                                                                              tokens, out);
    } else {
        bf16_gemv_scalar_kernel<<<static_cast<unsigned>(outputs), kLanes, 0, stream>>>(
            weights, x, width, tokens, out);
    }
}

void norm_rows(hipStream_t stream, const float* x, const float* weight, int64_t rows, int cols,
               float eps, float* out) {
    rmsnorm_kernel<<<static_cast<unsigned>(rows), kNormThreads, 0, stream>>>(x, weight, cols, eps,
                                                                           out);
}

void norm_heads(hipStream_t stream, const float* x, const float* weight, int64_t rows, int heads,
                int head_dim, float* out) {
    head_rmsnorm_kernel<<<static_cast<unsigned>(rows * heads), kNormThreads, 0, stream>>>(
        x, weight, head_dim, kHeadNormEps, out);
}

void rope(hipStream_t stream, float* values, int64_t rows, int heads, int head_dim,
          int64_t start_position, int64_t theta) {
    const dim3 grid(static_cast<unsigned>(rows), static_cast<unsigned>(heads));
    rope_kernel<<<grid, 64, 0, stream>>>(values, heads, head_dim, start_position,
                                         static_cast<float>(theta));
}

void conv(hipStream_t stream, const float* in, const uint16_t* base, const float* coeff, int rows,
          int width, int kernel, int group, int side, float* out) {
    const dim3 grid(static_cast<unsigned>(rows), 2);
    conv_kernel<<<grid, 256, 0, stream>>>(in, base, coeff, width, kernel, group, side, out);
}

} // namespace

Drafter* create_drafter(const DrafterWeights& weights, std::string& error) {
    if (!weights.config.validate(error)) return nullptr;
    auto drafter = std::make_unique<Drafter>();
    drafter->config = weights.config;
    drafter->host = &weights;
    const DrafterConfig& c = weights.config;
    if (!upload_matrix(drafter->fc, weights.fc, error) ||
        !upload_floats(drafter->hidden_norm, weights.hidden_norm, error, "drafter hidden norm") ||
        !upload_floats(drafter->output_norm, weights.output_norm, error, "drafter output norm") ||
        !upload_bits(drafter->selector_hidden, weights.selector_hidden, error, "selector") ||
        !upload_bits(drafter->predecessor, weights.predecessor_codebook, error, "predecessor") ||
        !upload_bits(drafter->successor, weights.successor_codebook, error, "successor")) {
        destroy_drafter(drafter.release());
        return nullptr;
    }
    drafter->layers.resize(static_cast<size_t>(c.layers));
    for (int64_t l = 0; l < c.layers; ++l) {
        const DrafterLayerWeights& src = weights.layers[static_cast<size_t>(l)];
        DeviceLayer& dst = drafter->layers[static_cast<size_t>(l)];
        if (!upload_bits(dst.attention_conv.base, src.attention_conv.base_kernel, error, "conv base") ||
            !upload_bits(dst.attention_conv.projection, src.attention_conv.kernel_projection,
                         error, "attention conv projection") ||
            !upload_bits(dst.mlp_conv.base, src.mlp_conv.base_kernel, error, "mlp conv base") ||
            !upload_bits(dst.mlp_conv.projection, src.mlp_conv.kernel_projection, error,
                         "mlp conv projection") ||
            !upload_floats(dst.input_norm, src.input_norm, error, "input norm") ||
            !upload_floats(dst.post_attention_norm, src.post_attention_norm, error,
                           "post attention norm") ||
            !upload_floats(dst.q_norm, src.q_norm, error, "q norm") ||
            !upload_floats(dst.k_norm, src.k_norm, error, "k norm") ||
            !upload_matrix(dst.q_proj, src.q_proj, error) ||
            !upload_matrix(dst.k_proj, src.k_proj, error) ||
            !upload_matrix(dst.v_proj, src.v_proj, error) ||
            !upload_matrix(dst.o_proj, src.o_proj, error) ||
            !upload_matrix(dst.gate_proj, src.gate_proj, error) ||
            !upload_matrix(dst.up_proj, src.up_proj, error) ||
            !upload_matrix(dst.down_proj, src.down_proj, error)) {
            destroy_drafter(drafter.release());
            return nullptr;
        }
    }
    return drafter.release();
}

void destroy_drafter(Drafter* drafter) {
    if (drafter == nullptr) return;
    drafter->fc.release();
    device_free(drafter->hidden_norm);
    device_free(drafter->output_norm);
    device_free(drafter->selector_hidden);
    device_free(drafter->predecessor);
    device_free(drafter->successor);
    for (DeviceLayer& layer : drafter->layers) layer.release();
    release_scratch(*drafter);
    delete drafter;
}

size_t drafter_bytes(const Drafter& drafter) {
    const DrafterConfig& c = drafter.config;
    size_t bytes = 0;
    auto matrix = [](const DeviceMatrix& m) {
        return static_cast<size_t>(m.rows * m.cols / 2 + 2 * m.rows * (m.cols / 256) * 2);
    };
    bytes += matrix(drafter.fc);
    bytes += static_cast<size_t>(c.selector_rank * c.hidden) * sizeof(uint16_t);
    bytes += static_cast<size_t>(c.hidden) * 2 * sizeof(float);
    bytes += static_cast<size_t>(c.vocab * c.selector_rank) * 2 * sizeof(uint16_t);
    for (const DeviceLayer& layer : drafter.layers) {
        bytes += matrix(layer.q_proj) + matrix(layer.k_proj) + matrix(layer.v_proj) +
                 matrix(layer.o_proj) + matrix(layer.gate_proj) + matrix(layer.up_proj) +
                 matrix(layer.down_proj);
        bytes += static_cast<size_t>(2 * c.conv_kernel * c.hidden) * sizeof(uint16_t);
        bytes += static_cast<size_t>(2 * c.dynamic_width() * c.hidden) * sizeof(uint16_t);
        bytes += static_cast<size_t>(2 * c.hidden + 2 * c.head_dim) * sizeof(float);
    }
    return bytes;
}

DrafterCache* create_drafter_cache(const DrafterConfig& config, int64_t capacity,
                                   std::string& error) {
    if (!config.validate(error)) return nullptr;
    if (capacity <= 0) {
        error = "drafter KV capacity must be positive";
        return nullptr;
    }
    auto cache = std::make_unique<DrafterCache>();
    cache->config = config;
    cache->capacity = capacity;
    cache->layers.resize(static_cast<size_t>(config.layers));
    const size_t row = static_cast<size_t>(config.kv_width());
    for (DrafterCacheLayer& layer : cache->layers) {
        layer.k = device_alloc<uint16_t>(static_cast<size_t>(capacity) * row * sizeof(uint16_t),
                                         error, "drafter cache k");
        layer.v = device_alloc<uint16_t>(static_cast<size_t>(capacity) * row * sizeof(uint16_t),
                                         error, "drafter cache v");
        if (layer.v == nullptr) {
            destroy_drafter_cache(cache.release());
            return nullptr;
        }
        (void)hipMemset(layer.k, 0, static_cast<size_t>(capacity) * row * sizeof(uint16_t));
        (void)hipMemset(layer.v, 0, static_cast<size_t>(capacity) * row * sizeof(uint16_t));
        cache->bytes += 2 * static_cast<size_t>(capacity) * row * sizeof(uint16_t);
    }
    return cache.release();
}

void destroy_drafter_cache(DrafterCache* cache) {
    if (cache == nullptr) return;
    for (DrafterCacheLayer& layer : cache->layers) {
        device_free(layer.k);
        device_free(layer.v);
    }
    delete cache;
}

size_t drafter_cache_bytes(const DrafterCache& cache) { return cache.bytes; }
int64_t drafter_cache_length(const DrafterCache& cache) { return cache.length; }

void drafter_cache_truncate(DrafterCache& cache, int64_t length) {
    if (length < 0 || length > cache.length) return;
    const size_t row = static_cast<size_t>(cache.config.kv_width());
    for (DrafterCacheLayer& layer : cache.layers) {
        (void)hipMemset(layer.k + static_cast<size_t>(length) * row, 0,
                        static_cast<size_t>(cache.length - length) * row * sizeof(uint16_t));
        (void)hipMemset(layer.v + static_cast<size_t>(length) * row, 0,
                        static_cast<size_t>(cache.length - length) * row * sizeof(uint16_t));
    }
    cache.length = length;
}

bool drafter_append_context(Drafter& drafter, DrafterCache& cache,
                            std::span<const float> tap_rows, std::string& error) {
    const DrafterConfig& c = drafter.config;
    const int64_t feature = c.feature_width();
    if (tap_rows.size() % static_cast<size_t>(feature) != 0) {
        error = "drafter tap rows are not a multiple of taps * hidden";
        return false;
    }
    const int64_t rows = static_cast<int64_t>(tap_rows.size()) / feature;
    if (rows == 0) return true;
    if (cache.length + rows > cache.capacity) {
        error = "drafter append exceeds the KV capacity";
        return false;
    }
    if (!ensure_scratch(drafter, rows, error)) return false;

    hipStream_t stream = nullptr;
    if (!hip_ok(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), error, "stream create")) {
        return false;
    }
    struct Guard {
        hipStream_t stream;
        ~Guard() { (void)hipStreamDestroy(stream); }
    } guard{stream};

    float* taps_dev = device_alloc<float>(tap_rows.size_bytes(), error, "drafter taps");
    if (taps_dev == nullptr) return false;
    const bool uploaded =
        hip_ok(hipMemcpy(taps_dev, tap_rows.data(), tap_rows.size_bytes(), hipMemcpyHostToDevice),
               error, "upload taps");
    if (!uploaded) {
        device_free(taps_dev);
        return false;
    }
    project(stream, drafter.fc, taps_dev, rows, drafter.fused);
    norm_rows(stream, drafter.fused, drafter.hidden_norm, rows, static_cast<int>(c.hidden),
              c.rms_norm_eps, drafter.normed);
    for (int64_t l = 0; l < c.layers; ++l) {
        const DeviceLayer& layer = drafter.layers[static_cast<size_t>(l)];
        DrafterCacheLayer& slot = cache.layers[static_cast<size_t>(l)];
        project(stream, layer.k_proj, drafter.normed, rows, drafter.k);
        project(stream, layer.v_proj, drafter.normed, rows, drafter.v);
        norm_heads(stream, drafter.k, layer.k_norm, rows, static_cast<int>(c.kv_heads),
                   static_cast<int>(c.head_dim), drafter.k);
        rope(stream, drafter.k, rows, static_cast<int>(c.kv_heads), static_cast<int>(c.head_dim),
             cache.length, c.rope_theta);
        store_kv_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
            slot.k, slot.v, drafter.k, drafter.v, cache.length, static_cast<int>(c.kv_width()));
    }
    device_free(taps_dev);
    if (!hip_ok(hipStreamSynchronize(stream), error, "drafter append sync")) return false;
    cache.length += rows;
    return true;
}

bool drafter_propose(Drafter& drafter, DrafterCache& cache, const MatrixView& embedding,
                     const MatrixView& lm_head, int32_t anchor, int64_t n,
                     std::span<int32_t> proposals, std::string& error,
                     std::span<float> hidden_out) {
    const DrafterConfig& c = drafter.config;
    if (n <= 0 || n + 1 > c.block_size) {
        error = "drafter propose: n must be in [1, block_size - 1]";
        return false;
    }
    if (proposals.size() < static_cast<size_t>(n)) {
        error = "drafter propose: proposal buffer is too small";
        return false;
    }
    if (!hidden_out.empty() && hidden_out.size() < static_cast<size_t>(n * c.hidden)) {
        error = "drafter propose: hidden buffer is too small";
        return false;
    }
    const int64_t position = cache.length;
    const int64_t rows = n + 1;
    if (position + rows > cache.capacity) {
        error = "drafter propose exceeds the KV capacity";
        return false;
    }
    if (anchor < 0 || anchor >= c.vocab) {
        error = "drafter propose: anchor token out of range";
        return false;
    }
    if (embedding.cols != c.hidden || lm_head.cols != c.hidden) {
        error = "drafter propose: target embedding/head width mismatch";
        return false;
    }
    if (!ensure_scratch(drafter, rows, error)) return false;

    hipStream_t stream = nullptr;
    if (!hip_ok(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking), error, "stream create")) {
        return false;
    }
    struct Guard {
        hipStream_t stream;
        ~Guard() { (void)hipStreamDestroy(stream); }
    } guard{stream};

    // [1] residual = the target's raw embedding rows [anchor, mask * n].
    std::vector<int32_t> block(static_cast<size_t>(rows));
    block[0] = anchor;
    for (int64_t r = 1; r < rows; ++r) block[static_cast<size_t>(r)] = c.mask_token_id;
    if (!hip_ok(hipMemcpy(drafter.block_tokens, block.data(), block.size() * sizeof(int32_t),
                          hipMemcpyHostToDevice),
                error, "upload block tokens")) {
        return false;
    }
    embedding_lookup(stream, embedding, drafter.block_tokens, rows, drafter.fused);

    const int64_t last_key = position + n;
    const int64_t dynamic = c.dynamic_width();
    for (int64_t l = 0; l < c.layers; ++l) {
        const DeviceLayer& layer = drafter.layers[static_cast<size_t>(l)];
        DrafterCacheLayer& slot = cache.layers[static_cast<size_t>(l)];
        // attention sublayer
        norm_rows(stream, drafter.fused, layer.input_norm, rows, static_cast<int>(c.hidden),
                  c.rms_norm_eps, drafter.normed);
        project_bf16(stream, layer.attention_conv.projection, dynamic,
                     static_cast<int64_t>(c.hidden), drafter.normed, rows, drafter.coeff);
        conv(stream, drafter.normed, layer.attention_conv.base, drafter.coeff,
             static_cast<int>(rows), static_cast<int>(c.hidden), static_cast<int>(c.conv_kernel),
             static_cast<int>(c.conv_group), 0, drafter.conv);
        project(stream, layer.q_proj, drafter.conv, rows, drafter.q);
        project(stream, layer.k_proj, drafter.conv, rows, drafter.k);
        project(stream, layer.v_proj, drafter.conv, rows, drafter.v);
        norm_heads(stream, drafter.q, layer.q_norm, rows, static_cast<int>(c.q_heads),
                   static_cast<int>(c.head_dim), drafter.q);
        norm_heads(stream, drafter.k, layer.k_norm, rows, static_cast<int>(c.kv_heads),
                   static_cast<int>(c.head_dim), drafter.k);
        rope(stream, drafter.q, rows, static_cast<int>(c.q_heads), static_cast<int>(c.head_dim),
             position, c.rope_theta);
        rope(stream, drafter.k, rows, static_cast<int>(c.kv_heads), static_cast<int>(c.head_dim),
             position, c.rope_theta);
        store_kv_kernel<<<static_cast<unsigned>(rows), 256, 0, stream>>>(
            slot.k, slot.v, drafter.k, drafter.v, position, static_cast<int>(c.kv_width()));
        const size_t shared = static_cast<size_t>(last_key + 1) * sizeof(float);
        attention_kernel<<<dim3(static_cast<unsigned>(rows), static_cast<unsigned>(c.q_heads)),
                           kNormThreads, shared, stream>>>(
            drafter.q, slot.k, slot.v, static_cast<int>(c.q_heads), static_cast<int>(c.kv_heads),
            static_cast<int>(c.head_dim), position, last_key, c.sliding_window,
            drafter.attention);
        project(stream, layer.o_proj, drafter.attention, rows, drafter.branch);
        conv(stream, drafter.branch, layer.attention_conv.base, drafter.coeff,
             static_cast<int>(rows), static_cast<int>(c.hidden), static_cast<int>(c.conv_kernel),
             static_cast<int>(c.conv_group), 1, drafter.conv);
        add_kernel<<<static_cast<unsigned>(ceil_div(rows * c.hidden, 256)), 256, 0, stream>>>(
            drafter.fused, drafter.conv, rows * c.hidden);

        // MLP sublayer
        norm_rows(stream, drafter.fused, layer.post_attention_norm, rows,
                  static_cast<int>(c.hidden), c.rms_norm_eps, drafter.normed);
        project_bf16(stream, layer.mlp_conv.projection, dynamic,
                     static_cast<int64_t>(c.hidden), drafter.normed, rows, drafter.coeff);
        conv(stream, drafter.normed, layer.mlp_conv.base, drafter.coeff, static_cast<int>(rows),
             static_cast<int>(c.hidden), static_cast<int>(c.conv_kernel),
             static_cast<int>(c.conv_group), 0, drafter.conv);
        project(stream, layer.gate_proj, drafter.conv, rows, drafter.gate);
        project(stream, layer.up_proj, drafter.conv, rows, drafter.up);
        swiglu_kernel<<<static_cast<unsigned>(ceil_div(rows * c.intermediate, 256)), 256, 0,
                        stream>>>(drafter.gate, drafter.up, rows * c.intermediate);
        project(stream, layer.down_proj, drafter.gate, rows, drafter.branch);
        conv(stream, drafter.branch, layer.mlp_conv.base, drafter.coeff, static_cast<int>(rows),
             static_cast<int>(c.hidden), static_cast<int>(c.conv_kernel),
             static_cast<int>(c.conv_group), 1, drafter.conv);
        add_kernel<<<static_cast<unsigned>(ceil_div(rows * c.hidden, 256)), 256, 0, stream>>>(
            drafter.fused, drafter.conv, rows * c.hidden);
    }

    // [7] output norm over rows 1..n (the anchor row is not read), then the
    // target head and the selector gate.
    norm_rows(stream, drafter.fused + c.hidden, drafter.output_norm, n,
              static_cast<int>(c.hidden), c.rms_norm_eps, drafter.hidden);
    project_view(stream, lm_head, drafter.hidden, n, drafter.logits);
    project_bf16(stream, drafter.selector_hidden, c.selector_rank,
                 static_cast<int64_t>(c.hidden), drafter.hidden, n, drafter.selector);
    if (!hip_ok(hipStreamSynchronize(stream), error, "drafter propose sync")) return false;

    std::vector<float> logits(static_cast<size_t>(n * c.vocab));
    std::vector<float> gate(static_cast<size_t>(n * c.selector_rank));
    if (!hip_ok(hipMemcpy(logits.data(), drafter.logits, logits.size() * sizeof(float),
                          hipMemcpyDeviceToHost),
                error, "download drafter logits") ||
        !hip_ok(hipMemcpy(gate.data(), drafter.selector, gate.size() * sizeof(float),
                          hipMemcpyDeviceToHost),
                error, "download drafter selector")) {
        return false;
    }
    if (!hidden_out.empty() &&
        !hip_ok(hipMemcpy(hidden_out.data(), drafter.hidden,
                          static_cast<size_t>(n * c.hidden) * sizeof(float),
                          hipMemcpyDeviceToHost),
                error, "download drafter hidden")) {
        return false;
    }
    drafter_select(logits, n, c.vocab, gate, c.selector_rank, drafter.host->predecessor_codebook,
                   drafter.host->successor_codebook, anchor, c.selector_top_k, proposals);
    return true;
}

} // namespace uka::glimmer::gpu
