#include "uka/qwen4_kernels.hpp"
#include "uka/q6k.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace uka;
using namespace uka::kernels;

namespace {

constexpr int hidden = 2048;
constexpr int ffn = 512;
constexpr int slots = RoutedMoeGroups::slots;
constexpr int max_rows = RoutedMoeGroups::max_rows;
constexpr int experts = RoutedMoeGroups::experts;

void check(hipError_t status) {
    if (status == hipSuccess) return;
    std::fprintf(stderr, "HIP error: %s\n", hipGetErrorString(status));
    std::exit(2);
}

template <typename T>
struct DeviceBuffer {
    T* data = nullptr;
    explicit DeviceBuffer(size_t n) { check(hipMalloc(&data, n * sizeof(T))); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { hipFree(data); }

    void upload(const std::vector<T>& values) {
        check(hipMemcpy(data, values.data(), values.size() * sizeof(T), hipMemcpyHostToDevice));
    }

    std::vector<T> download(size_t count) const {
        std::vector<T> values(count);
        check(hipMemcpy(values.data(), data, count * sizeof(T), hipMemcpyDeviceToHost));
        return values;
    }
};

size_t block_bytes(TensorType type) {
    switch (type) {
        case TensorType::Q4_K: return sizeof(BlockQ4_K);
        case TensorType::Q5_K: return sizeof(BlockQ5_K);
        case TensorType::IQ4_XS: return sizeof(BlockIQ4_XS);
        default: return kQ6KBlockBytes;
    }
}

void upload_weights(DeviceBuffer<uint8_t>& buffer, TensorType type, size_t stride,
                    std::mt19937& random) {
    const size_t block = block_bytes(type);
    std::vector<uint8_t> bytes(16 * stride);
    for (auto& byte : bytes) byte = static_cast<uint8_t>(random());
    for (size_t i = 0; i < bytes.size(); i += block) {
        const size_t scale = i + (type == TensorType::Q6_K ? 208 : 0);
        bytes[scale] = 0;
        bytes[scale + 1] = 0x1c; // FP16 2^-8, keep every output finite.
        if (type == TensorType::Q4_K || type == TensorType::Q5_K) {
            bytes[i + 2] = 0;
            bytes[i + 3] = 0x14;
        }
    }
    buffer.upload(bytes);
}

bool compare(TensorType gate_type, TensorType up_type, TensorType down_type) {
    const size_t gate_stride = hidden / 256 * ffn * block_bytes(gate_type);
    const size_t up_stride = hidden / 256 * ffn * block_bytes(up_type);
    const size_t down_stride = ffn / 256 * hidden * block_bytes(down_type);
    DeviceBuffer<uint8_t> gate(16 * gate_stride), up(16 * up_stride), down(16 * down_stride);
    std::mt19937 random(17);
    upload_weights(gate, gate_type, gate_stride, random);
    upload_weights(up, up_type, up_stride, random);
    upload_weights(down, down_type, down_stride, random);

    std::vector<float> input(max_rows * hidden);
    std::vector<__half> input_half(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(int(random() % 129) - 64) / 1024.0f;
        input_half[i] = __float2half(input[i]);
    }
    DeviceBuffer<float> x(input.size());
    DeviceBuffer<__half> x_half(input.size());
    DeviceBuffer<BlockQ8_1> x_q8(input.size() / 32);
    x.upload(input);
    x_half.upload(input_half);
    launch_quantize_q8_1(x.data, x_q8.data, input.size(), nullptr);

    DeviceBuffer<int32_t> ids(max_rows * slots);
    DeviceBuffer<float> weights(max_rows * slots), inter(max_rows * slots * ffn);
    DeviceBuffer<float> contributions(max_rows * slots * hidden);
    DeviceBuffer<__half> expected(input.size()), actual(input.size());
    DeviceBuffer<RoutedMoeGroups> groups(1);
    const bool check_swiglu = gate_type == up_type &&
        (gate_type == TensorType::Q5_K || gate_type == TensorType::IQ4_XS);
    for (int rows = 1; rows <= max_rows; ++rows) {
        std::vector<int32_t> routes(rows * slots);
        std::vector<float> router_weights(routes.size());
        for (int r = 0; r < rows; ++r) {
            for (int s = 0; s < slots; ++s) {
                // Expert 0 sees all rows, other experts see partial overlap.
                routes[r * slots + s] = s == 0 ? 0 : 1 + (r + s) % 15;
                router_weights[r * slots + s] = float(1 + random() % 32) / 256.0f;
            }
        }
        routes.back() = -1;
        ids.upload(routes);
        weights.upload(router_weights);
        launch_fused_experts_r9700_device(
            gate_type, up_type, down_type, gate.data, up.data, down.data,
            gate_stride, up_stride, down_stride, nullptr, ids.data, weights.data,
            x_q8.data, x_half.data, inter.data, expected.data, hidden, ffn, slots, nullptr, rows, experts);
        const auto ref_inter = check_swiglu ? inter.download(rows * slots * ffn) : std::vector<float>{};
        check(hipMemset(inter.data, 0xff, rows * slots * ffn * sizeof(float)));
        check(hipMemset(actual.data, 0xff, rows * hidden * sizeof(__half)));
        launch_grouped_routed_moe(
            gate_type, up_type, down_type, gate.data, up.data, down.data,
            gate_stride, up_stride, down_stride, ids.data, weights.data, x_q8.data,
            x_half.data, groups.data, inter.data, contributions.data, actual.data, rows, nullptr);
        check(hipGetLastError());

        if (check_swiglu) {
            const auto result_inter = inter.download(ref_inter.size());
            for (size_t pair = 0; pair + 1 < routes.size(); ++pair) {
                const size_t offset = pair * ffn;
                if (std::memcmp(ref_inter.data() + offset, result_inter.data() + offset,
                                ffn * sizeof(float)) != 0) {
                    std::fprintf(stderr, "FP32 SwiGLU mismatch for quant type %d, rows=%d, pair=%zu\n",
                                 int(gate_type), rows, pair);
                    return false;
                }
            }
        }

        const auto ref = expected.download(rows * hidden);
        const auto result = actual.download(rows * hidden);
        for (size_t i = 0; i < ref.size(); ++i) {
            if (!std::isfinite(__half2float(result[i])) ||
                std::memcmp(&ref[i], &result[i], sizeof(__half)) != 0) {
                std::fprintf(stderr, "Mismatch for quant types %d/%d/%d, rows=%d, index=%zu: %g vs %g\n",
                             int(gate_type), int(up_type), int(down_type), rows, i,
                             __half2float(ref[i]), __half2float(result[i]));
                return false;
            }
        }
    }
    return true;
}

} // namespace

int main() {
    using enum TensorType;
    for (const auto& types : {std::array{Q4_K, Q4_K, Q6_K}, std::array{IQ4_XS, IQ4_XS, Q4_K},
                              std::array{Q6_K, Q4_K, IQ4_XS}, std::array{Q4_K, Q6_K, Q6_K},
                              std::array{Q4_K, Q4_K, Q5_K}, std::array{Q5_K, Q5_K, Q5_K}}) {
        if (!compare(types[0], types[1], types[2])) return 1;
    }
    std::puts("Grouped routed MoE: rows 1–16 bitwise exact (FP16 output and Q5_K/IQ4_XS FP32 SwiGLU)");
}
