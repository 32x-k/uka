#include "uka/prefill_kernels.hpp"
#include "uka/q6k.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace uka;
using namespace uka::kernels;

namespace {

void check(hipError_t status, const char* what) {
    if (status == hipSuccess) return;
    std::fprintf(stderr, "HIP error in %s: %s\n", what, hipGetErrorString(status));
    std::exit(2);
}

template <typename T>
struct DeviceBuffer {
    T* data = nullptr;
    explicit DeviceBuffer(size_t n) { check(hipMalloc(&data, n * sizeof(T)), "hipMalloc"); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { hipFree(data); }

    void upload(const std::vector<T>& values) {
        check(hipMemcpy(data, values.data(), values.size() * sizeof(T), hipMemcpyHostToDevice), "upload");
    }

    std::vector<T> download(size_t count) const {
        std::vector<T> values(count);
        check(hipMemcpy(values.data(), data, count * sizeof(T), hipMemcpyDeviceToHost), "download");
        return values;
    }
};

float fp16_bits_to_float(uint16_t bits) {
    __half h;
    std::memcpy(&h, &bits, sizeof(h));
    return __half2float(h);
}

void get_scale_min_k4_host(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);
    }
}

float ref_q5k_weight(const uint8_t* blk, int j) {
    const uint16_t d_bits = uint16_t(blk[0]) | (uint16_t(blk[1]) << 8);
    const uint16_t m_bits = uint16_t(blk[2]) | (uint16_t(blk[3]) << 8);
    const uint8_t* scales = blk + 4;
    const uint8_t* qh = blk + 16;
    const uint8_t* qs = blk + 48;
    const int p = j >> 6;
    const int rem = j & 63;
    const int hi = rem >> 5;
    const int lane = rem & 31;
    uint8_t sc, mn;
    get_scale_min_k4_host(2 * p + hi, scales, sc, mn);
    const uint8_t qb = qs[p * 32 + lane];
    const uint32_t low = hi ? (qb >> 4) : (qb & 0x0Fu);
    const uint32_t q = low | (((qh[lane] >> (2 * p + hi)) & 1u) << 4);
    const float scale = fp16_bits_to_float(d_bits) * float(sc);
    const float min_v = fp16_bits_to_float(m_bits) * float(mn);
    return std::fma(scale, float(q), -min_v);
}

bool test_dequant_q6k_8_unit() {
    constexpr int blocks = 3;
    constexpr int test_block = 1;
    std::mt19937 rng(0x516b);
    std::vector<uint8_t> row(blocks * kQ6KBlockBytes);
    for (uint8_t& byte : row) byte = static_cast<uint8_t>(rng());
    for (int b = 0; b < blocks; ++b) {
        uint8_t* blk = row.data() + size_t(b) * kQ6KBlockBytes;
        blk[208] = 0x00;
        blk[209] = 0x3c; // exactly 1.0: controlled products are exactly representable.
        for (int i = 0; i < 16; ++i) blk[192 + i] = static_cast<uint8_t>(int(rng() % 3) - 1);
    }

    DeviceBuffer<uint8_t> weights(row.size());
    DeviceBuffer<__half> out(256);
    weights.upload(row);
    check(hipMemset(out.data, 0, 256 * sizeof(__half)), "memset dequant out");
    launch_test_dequant_q6k_8(weights.data, test_block, out.data, nullptr);
    check(hipGetLastError(), "launch dequant_q6k_8 test");
    check(hipDeviceSynchronize(), "sync dequant_q6k_8 test");
    const auto got = out.download(256);

    const uint8_t* blk = row.data() + size_t(test_block) * kQ6KBlockBytes;
    int exact = 0;
    for (int tid = 0; tid < 32; ++tid) {
        const int sub = tid >> 2;
        const int load_c = (tid & 3) << 3;
        for (int i = 0; i < 8; ++i) {
            const int j = sub * 32 + load_c + i;
            const float want = q6k_weight_at(blk, j);
            const float actual = __half2float(got[tid * 8 + i]);
            if (actual == want) {
                ++exact;
            } else {
                std::fprintf(stderr,
                             "dequant_q6k_8 mismatch sub=%d load_c=%d i=%d j=%d: got %.9g want %.9g\n",
                             sub, load_c, i, j, actual, want);
                return false;
            }
        }
    }
    std::printf("dequant_q6k_8 unit: %d/256 exact (all sub 0..7, load_c 0/8/16/24)\n", exact);
    return exact == 256;
}

float ref_k_weight(TensorType type, const uint8_t* blk, int j) {
    return type == TensorType::Q6_K ? q6k_weight_at(blk, j) : ref_q5k_weight(blk, j);
}

bool test_stage2_wmma_k(TensorType type) {
    constexpr int H = 64;
    constexpr int FFN = 256;
    constexpr int T = 256;
    constexpr int tasks_n = 4;
    const size_t block_bytes = type == TensorType::Q6_K ? size_t(kQ6KBlockBytes) : sizeof(BlockQ5_K);

    std::mt19937 rng(type == TensorType::Q6_K ? 0x606b : 0x505b);
    std::vector<uint8_t> weights(H * block_bytes);
    for (uint8_t& byte : weights) byte = static_cast<uint8_t>(rng());
    for (int row = 0; row < H; ++row) {
        uint8_t* blk = weights.data() + size_t(row) * block_bytes;
        if (type == TensorType::Q6_K) {
            blk[208] = 0x00;
            blk[209] = 0x1c; // 2^-8, finite moderate products.
        } else {
            blk[0] = 0x00;
            blk[1] = 0x1c; // d = 2^-8
            blk[2] = 0x00;
            blk[3] = 0x14; // dmin = 2^-12
        }
    }

    std::vector<MoeWmmaTask> tasks(tasks_n);
    for (int i = 0; i < tasks_n; ++i) tasks[i] = {0, i * 64, 64};
    std::vector<int32_t> pair_tok(T);
    for (int i = 0; i < T; ++i) pair_tok[i] = i;
    std::vector<float> pair_w(T, 1.0f);
    std::vector<float> inter(T * FFN, 0.0f);
    for (int i = 0; i < T; ++i) inter[size_t(i) * FFN + i] = 1.0f;
    std::vector<float> out_zero(T * H, 0.0f);

    DeviceBuffer<uint8_t> w(weights.size());
    DeviceBuffer<const void*> ptrs(1);
    DeviceBuffer<MoeWmmaTask> dev_tasks(tasks.size());
    DeviceBuffer<int32_t> dev_tok(pair_tok.size());
    DeviceBuffer<int32_t> dev_slot(pair_tok.size());
    DeviceBuffer<float> dev_w(pair_w.size()), dev_inter(inter.size()), dev_out(out_zero.size()), dev_scratch(out_zero.size());
    w.upload(weights);
    dev_tasks.upload(tasks);
    dev_tok.upload(pair_tok);
    dev_slot.upload(std::vector<int32_t>(T, 0));
    dev_w.upload(pair_w);
    dev_inter.upload(inter);
    dev_out.upload(out_zero);

    const void* host_ptrs[1] = {w.data};
    check(hipMemcpy(ptrs.data, host_ptrs, sizeof(host_ptrs), hipMemcpyHostToDevice), "upload weight pointers");
    launch_test_grouped_moe_stage2_wmma_k(type, ptrs.data, dev_tasks.data, dev_tok.data, dev_w.data,
                                          dev_inter.data, dev_slot.data, dev_scratch.data, dev_out.data,
                                          tasks_n, H, FFN, T, 1, nullptr);
    check(hipGetLastError(), "launch grouped_moe_stage2_wmma_k test");
    check(hipDeviceSynchronize(), "sync grouped_moe_stage2_wmma_k test");
    const auto got = dev_out.download(out_zero.size());

    int exact = 0;
    for (int tok = 0; tok < T; ++tok) {
        for (int row_i = 0; row_i < H; ++row_i) {
            const uint8_t* blk = weights.data() + size_t(row_i) * block_bytes;
            const float ref = ref_k_weight(type, blk, tok);
            const float want = __half2float(__float2half(ref));
            const float actual = got[size_t(tok) * H + row_i];
            if (actual == want) {
                ++exact;
            } else {
                std::fprintf(stderr,
                             "stage2 WMMA-K mismatch type=%d tok=%d row=%d: got %.9g want %.9g (raw ref %.9g)\n",
                             int(type), tok, row_i, actual, want, ref);
                return false;
            }
        }
    }
    std::printf("stage2 WMMA-K %s one-hot parity: %d/%d exact\n",
                type == TensorType::Q6_K ? "Q6_K" : "Q5_K", exact, T * H);
    return exact == T * H;
}

bool test_stage2_wmma_k_dense(TensorType type) {
    constexpr int H = 64;
    constexpr int FFN = 256;
    constexpr int T = 128;
    constexpr int tasks_n = 2;
    const size_t block_bytes = type == TensorType::Q6_K ? size_t(kQ6KBlockBytes) : sizeof(BlockQ5_K);

    std::mt19937 rng(type == TensorType::Q6_K ? 0x606c : 0x505c);
    std::uniform_real_distribution<float> act_dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> rw_dist(0.05f, 1.0f);
    std::vector<uint8_t> weights(H * block_bytes);
    for (uint8_t& byte : weights) byte = static_cast<uint8_t>(rng());
    for (int row = 0; row < H; ++row) {
        uint8_t* blk = weights.data() + size_t(row) * block_bytes;
        if (type == TensorType::Q6_K) {
            blk[208] = 0x00;
            blk[209] = 0x1c; // d = 2^-8
        } else {
            blk[0] = 0x00;
            blk[1] = 0x1c; // d = 2^-8
            blk[2] = 0x00;
            blk[3] = 0x14; // dmin = 2^-12
        }
    }

    std::vector<MoeWmmaTask> tasks(tasks_n);
    for (int i = 0; i < tasks_n; ++i) tasks[i] = {0, i * 64, 64};
    std::vector<int32_t> pair_tok(T);
    std::vector<float> pair_w(T);
    std::vector<float> inter(T * FFN);
    std::vector<float> out_zero(T * H, 0.0f);
    for (int i = 0; i < T; ++i) {
        pair_tok[i] = i;
        pair_w[i] = rw_dist(rng);
        for (int k = 0; k < FFN; ++k) inter[size_t(i) * FFN + k] = act_dist(rng);
    }

    DeviceBuffer<uint8_t> w(weights.size());
    DeviceBuffer<const void*> ptrs(1);
    DeviceBuffer<MoeWmmaTask> dev_tasks(tasks.size());
    DeviceBuffer<int32_t> dev_tok(pair_tok.size());
    DeviceBuffer<int32_t> dev_slot(pair_tok.size());
    DeviceBuffer<float> dev_w(pair_w.size()), dev_inter(inter.size()), dev_out(out_zero.size()), dev_scalar_out(out_zero.size()), dev_scratch(out_zero.size());
    DeviceBuffer<int32_t> dev_offsets(2);
    w.upload(weights);
    dev_tasks.upload(tasks);
    dev_tok.upload(pair_tok);
    dev_slot.upload(std::vector<int32_t>(T, 0));
    dev_w.upload(pair_w);
    dev_inter.upload(inter);
    dev_out.upload(out_zero);
    dev_scalar_out.upload(out_zero);
    dev_offsets.upload(std::vector<int32_t>{0, T});

    const void* host_ptrs[1] = {w.data};
    check(hipMemcpy(ptrs.data, host_ptrs, sizeof(host_ptrs), hipMemcpyHostToDevice), "upload dense weight pointers");
    launch_test_grouped_moe_stage2_wmma_k(type, ptrs.data, dev_tasks.data, dev_tok.data, dev_w.data,
                                          dev_inter.data, dev_slot.data, dev_scratch.data, dev_out.data,
                                          tasks_n, H, FFN, T, 1, nullptr);
    check(hipGetLastError(), "launch dense grouped_moe_stage2_wmma_k test");
    check(hipDeviceSynchronize(), "sync dense grouped_moe_stage2_wmma_k test");
    const auto got = dev_out.download(out_zero.size());
    launch_test_grouped_moe_stage2_scalar(type, ptrs.data, dev_offsets.data, dev_tok.data, dev_w.data,
                                          dev_inter.data, dev_scalar_out.data, 1, H, FFN, nullptr);
    check(hipGetLastError(), "launch dense grouped_moe_stage2 scalar test");
    check(hipDeviceSynchronize(), "sync dense grouped_moe_stage2 scalar test");
    const auto got_scalar = dev_scalar_out.download(out_zero.size());

    double max_abs = 0.0;
    double max_rel = 0.0;
    double scalar_max_abs = 0.0;
    double scalar_max_rel = 0.0;
    size_t bad = 0;
    size_t scalar_bad = 0;
    for (int tok = 0; tok < T; ++tok) {
        for (int row_i = 0; row_i < H; ++row_i) {
            const uint8_t* blk = weights.data() + size_t(row_i) * block_bytes;
            float sum = 0.0f;
            float scalar_sum = 0.0f;
            for (int k = 0; k < FFN; ++k) {
                const float x = inter[size_t(tok) * FFN + k];
                const float wr = ref_k_weight(type, blk, k);
                const float a = __half2float(__float2half(x));
                const float ww = __half2float(__float2half(wr));
                sum = std::fma(a, ww, sum);
                scalar_sum = std::fma(x, wr, scalar_sum);
            }
            const float want = pair_w[tok] * sum;
            const float actual = got[size_t(tok) * H + row_i];
            const double diff = std::fabs(double(actual) - double(want));
            max_abs = std::max(max_abs, diff);
            max_rel = std::max(max_rel, diff / std::max(1e-6, std::fabs(double(want))));
            if (diff > 2e-3 && diff / std::max(1e-6, std::fabs(double(want))) > 1e-3) {
                if (++bad <= 3) {
                    std::fprintf(stderr,
                                 "stage2 WMMA-K dense mismatch type=%d tok=%d row=%d: got %.9g want %.9g diff %.9g\n",
                                 int(type), tok, row_i, actual, want, diff);
                }
            }

            const float scalar_want = pair_w[tok] * scalar_sum;
            const float scalar_actual = got_scalar[size_t(tok) * H + row_i];
            const double scalar_diff = std::fabs(double(scalar_actual) - double(scalar_want));
            scalar_max_abs = std::max(scalar_max_abs, scalar_diff);
            scalar_max_rel = std::max(scalar_max_rel, scalar_diff / std::max(1e-6, std::fabs(double(scalar_want))));
            if (scalar_diff > 2e-3 && scalar_diff / std::max(1e-6, std::fabs(double(scalar_want))) > 1e-3) {
                if (++scalar_bad <= 3) {
                    std::fprintf(stderr,
                                 "stage2 scalar dense mismatch type=%d tok=%d row=%d: got %.9g want %.9g diff %.9g\n",
                                 int(type), tok, row_i, scalar_actual, scalar_want, scalar_diff);
                }
            }
        }
    }
    std::printf("stage2 WMMA-K %s dense parity: max_abs=%.6g max_rel=%.6g bad=%zu/%d\n",
                type == TensorType::Q6_K ? "Q6_K" : "Q5_K", max_abs, max_rel, bad, T * H);
    std::printf("stage2 scalar %s dense parity: max_abs=%.6g max_rel=%.6g bad=%zu/%d\n",
                type == TensorType::Q6_K ? "Q6_K" : "Q5_K", scalar_max_abs, scalar_max_rel, scalar_bad, T * H);
    return bad == 0 && scalar_bad == 0;
}

bool test_stage2_slot_reduce_deterministic(TensorType type) {
    constexpr int H = 64;
    constexpr int FFN = 256;
    constexpr int T = 8;
    constexpr int top_k = 4;
    constexpr int P = T * top_k;
    const size_t block_bytes = type == TensorType::Q6_K ? size_t(kQ6KBlockBytes) : sizeof(BlockQ5_K);

    std::mt19937 rng(type == TensorType::Q6_K ? 0x606d : 0x505d);
    std::uniform_real_distribution<float> act_dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> rw_dist(0.05f, 1.0f);
    std::vector<uint8_t> weights(H * block_bytes);
    for (uint8_t& byte : weights) byte = static_cast<uint8_t>(rng());
    for (int row = 0; row < H; ++row) {
        uint8_t* blk = weights.data() + size_t(row) * block_bytes;
        if (type == TensorType::Q6_K) {
            blk[208] = 0x00;
            blk[209] = 0x1c;
        } else {
            blk[0] = 0x00;
            blk[1] = 0x1c;
            blk[2] = 0x00;
            blk[3] = 0x14;
        }
    }

    std::vector<MoeWmmaTask> tasks{{0, 0, P}};
    std::vector<int32_t> pair_tok(P), pair_slot(P);
    std::vector<float> pair_w(P), inter(P * FFN);
    for (int slot = 0; slot < top_k; ++slot) {
        for (int tok = 0; tok < T; ++tok) {
            const int p = slot * T + tok;
            pair_tok[p] = tok;
            pair_slot[p] = slot;
            pair_w[p] = rw_dist(rng);
            for (int k = 0; k < FFN; ++k) inter[size_t(p) * FFN + k] = act_dist(rng);
        }
    }

    DeviceBuffer<uint8_t> w(weights.size());
    DeviceBuffer<const void*> ptrs(1);
    DeviceBuffer<MoeWmmaTask> dev_tasks(tasks.size());
    DeviceBuffer<int32_t> dev_tok(P), dev_slot(P);
    DeviceBuffer<float> dev_w(P), dev_inter(inter.size());
    DeviceBuffer<float> dev_scratch(size_t(top_k) * T * H), dev_out(size_t(T) * H);
    w.upload(weights);
    dev_tasks.upload(tasks);
    dev_tok.upload(pair_tok);
    dev_slot.upload(pair_slot);
    dev_w.upload(pair_w);
    dev_inter.upload(inter);
    const void* host_ptrs[1] = {w.data};
    check(hipMemcpy(ptrs.data, host_ptrs, sizeof(host_ptrs), hipMemcpyHostToDevice), "upload deterministic weight pointers");

    std::vector<float> outputs[2];
    for (int rep = 0; rep < 2; ++rep) {
        check(hipMemset(dev_out.data, 0, size_t(T) * H * sizeof(float)), "memset deterministic out");
        launch_test_grouped_moe_stage2_wmma_k(type, ptrs.data, dev_tasks.data, dev_tok.data, dev_w.data,
                                              dev_inter.data, dev_slot.data, dev_scratch.data, dev_out.data,
                                              1, H, FFN, T, top_k, nullptr);
        check(hipGetLastError(), "launch deterministic grouped_moe_stage2_wmma_k test");
        check(hipDeviceSynchronize(), "sync deterministic grouped_moe_stage2_wmma_k test");
        outputs[rep] = dev_out.download(size_t(T) * H);
    }
    if (std::memcmp(outputs[0].data(), outputs[1].data(), size_t(T) * H * sizeof(float)) != 0) {
        std::fprintf(stderr, "stage2 WMMA-K deterministic repeat mismatch type=%d\n", int(type));
        return false;
    }

    const auto scratch = dev_scratch.download(size_t(top_k) * T * H);
    size_t bad = 0;
    for (int tok = 0; tok < T; ++tok) {
        for (int col = 0; col < H; ++col) {
            float acc = 0.0f;
            for (int slot = 0; slot < top_k; ++slot) {
                acc += scratch[(static_cast<size_t>(slot) * T + tok) * H + col];
            }
            if (std::memcmp(&acc, &outputs[0][size_t(tok) * H + col], sizeof(float)) != 0) ++bad;
        }
    }
    std::printf("stage2 WMMA-K %s slot reduce: repeat bit-exact, fixed-order mismatches=%zu/%d\n",
                type == TensorType::Q6_K ? "Q6_K" : "Q5_K", bad, T * H);
    return bad == 0;
}

} // namespace

int main() {
    if (!test_dequant_q6k_8_unit()) return 1;
    if (!test_stage2_wmma_k(TensorType::Q6_K)) return 1;
    if (!test_stage2_wmma_k(TensorType::Q5_K)) return 1;
    if (!test_stage2_wmma_k_dense(TensorType::Q6_K)) return 1;
    if (!test_stage2_wmma_k_dense(TensorType::Q5_K)) return 1;
    if (!test_stage2_slot_reduce_deterministic(TensorType::Q6_K)) return 1;
    if (!test_stage2_slot_reduce_deterministic(TensorType::Q5_K)) return 1;
    std::puts("PASS prefill MoE WMMA-K dequant, one-hot, dense parity, and deterministic slot reduce");
    return 0;
}
