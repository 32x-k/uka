#include "uka/moe_quant.hpp"
#include "uka/q6k.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

float ref_fp16(uint16_t h) {
    const int sign = (h >> 15) & 1;
    const int exp = (h >> 10) & 31;
    const int mant = h & 1023;
    float v;
    if (exp == 0) v = std::ldexp(static_cast<float>(mant), -24);
    else if (exp == 31) v = mant ? NAN : INFINITY;
    else v = std::ldexp(static_cast<float>(1024 + mant), exp - 25);
    return sign ? -v : v;
}

// Independent scalar transcription of ggml dequantize_row_q6_K.
float ref_q6k_weight(const uint8_t* blk, int i) {
    const uint8_t* ql = blk;
    const uint8_t* qh = blk + 128;
    const auto* sc = reinterpret_cast<const int8_t*>(blk + 192);
    const float d = ref_fp16(uint16_t(blk[208]) | (uint16_t(blk[209]) << 8));
    const int half = i / 128;
    const int base = i % 128;
    const int part = base / 32;
    const int l = base % 32;
    const int is = l / 16;
    const uint8_t* qlo = ql + half * 64 + l;
    const uint8_t qhb = qh[half * 32 + l];
    int q;
    if (part == 0)      q = (qlo[0] & 0x0F) | (((qhb >> 0) & 3) << 4);
    else if (part == 1) q = (qlo[32] & 0x0F) | (((qhb >> 2) & 3) << 4);
    else if (part == 2) q = (qlo[0] >> 4)   | (((qhb >> 4) & 3) << 4);
    else                q = (qlo[32] >> 4)   | (((qhb >> 6) & 3) << 4);
    return d * float(sc[half * 8 + is + 2 * part]) * float(q - 32);
}

void require(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", msg);
        std::exit(1);
    }
}

} // namespace

int main() {
    using namespace uka;
    std::mt19937 rng(0x6b36u);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    constexpr int blocks = 3;
    constexpr int elems = blocks * kQ6KBlockElems;
    std::vector<uint8_t> row(blocks * kQ6KBlockBytes);
    for (uint8_t& b : row) b = static_cast<uint8_t>(byte_dist(rng));
    // Keep the fp16 super-scales finite and moderate while exercising sign/subnormal bits.
    for (int b = 0; b < blocks; ++b) {
        row[size_t(b) * kQ6KBlockBytes + 208] = static_cast<uint8_t>(0x00 + b);
        row[size_t(b) * kQ6KBlockBytes + 209] = 0x3c; // approximately 1.0, plus low mantissa bits
    }

    float max_diff = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const uint8_t* blk = row.data() + size_t(b) * kQ6KBlockBytes;
        for (int i = 0; i < kQ6KBlockElems; ++i) {
            max_diff = std::max(max_diff, std::fabs(ref_q6k_weight(blk, i) - q6k_weight_at(blk, i)));
        }
    }
    require(max_diff == 0.0f, "Q6_K scalar weight extraction differs from independent oracle");

    std::vector<float> x(elems);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    for (float& v : x) v = xdist(rng);
    auto lane0 = [&](int idx) { return x[idx]; };
    const float lane_dot = dot_q6_k_lane(row.data(), lane0, blocks, 0);
    double ref_dot = 0.0;
    for (int b = 0; b < blocks; ++b) {
        const uint8_t* blk = row.data() + size_t(b) * kQ6KBlockBytes;
        for (int i = 0; i < kQ6KBlockElems; ++i) {
            if ((i % 32) == 0) ref_dot += double(ref_q6k_weight(blk, i)) * x[b * kQ6KBlockElems + i];
        }
    }
    require(std::fabs(double(lane_dot) - ref_dot) <= 1e-4 * (1.0 + std::fabs(ref_dot)),
            "Q6_K lane-zero dot differs from oracle");

    static_assert(moe_stage1_type_supported(TensorType::Q4_K));
    static_assert(moe_stage1_type_supported(TensorType::Q5_K));
    static_assert(moe_stage1_type_supported(TensorType::Q6_K));
    static_assert(moe_stage1_type_supported(TensorType::IQ4_XS));
    static_assert(!moe_stage1_type_supported(TensorType::Q8_0));
    static_assert(moe_down_type_supported(TensorType::Q5_1));
    static_assert(moe_down_type_supported(TensorType::Q8_0));
    static_assert(moe_down_type_supported(TensorType::Q4_K));
    static_assert(moe_down_type_supported(TensorType::Q5_K));
    static_assert(moe_down_type_supported(TensorType::Q6_K));
    static_assert(!moe_down_type_supported(TensorType::Q8_1));
    static_assert(q6k_supported_dims(2048));
    static_assert(!q6k_supported_dims(2047));

    std::printf("PASS q6k cpu oracle and type coverage\n");
    return 0;
}
