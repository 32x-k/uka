// GPU parity tests for the Muse Glimmer 1.5 30B fractional_q4 W4A8 kernels and
// the hybrid-KV text graph.
//
// Everything here is synthetic: no checkpoint is read. The tests compare the
// device kernels against the scalar CPU oracle (uka::glimmer::glimmer_forward_cpu
// and the P0 fractional_q4 helpers) at the canonical 4096x6656 / 19968x6656 /
// 6656x19968 / 202048x6656 shapes and at a mini graph configuration.

#include "glimmer_attention.hpp"
#include "glimmer_bf16.hpp"
#include "uka/glimmer_drafter_gpu.hpp"
#include "uka/glimmer_fractional_q4.hpp"
#include "uka/glimmer_gpu.hpp"
#include "uka/glimmer_speculative_gpu.hpp"
#include "uka/glimmer_graph.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace uka::glimmer;
using namespace uka::glimmer::gpu;

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL %s\n", what.c_str());
        ++g_failures;
    }
}

// ---------------------------------------------------------------------------
// Synthetic packed matrix + CPU W4A8 reference (integer group identity)
// ---------------------------------------------------------------------------
struct HostMatrix {
    std::vector<uint8_t> packed;
    std::vector<uint16_t> scale;
    std::vector<uint16_t> offset;
    FractionalMatrix view;
};

HostMatrix make_matrix(int64_t rows, int64_t cols, uint64_t seed, double scale_lo = 0.002,
                       double scale_hi = 0.02) {
    HostMatrix out;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> weight_scale(scale_lo, scale_hi);
    std::uniform_real_distribution<double> zero_point(-8.0, 8.0);
    const int64_t groups = cols / kFractionalQ4GroupSize;
    out.packed.resize(static_cast<size_t>(rows * cols / 2));
    out.scale.resize(static_cast<size_t>(rows * groups));
    out.offset.resize(static_cast<size_t>(rows * groups));
    for (auto& byte : out.packed) {
        const uint8_t lo = static_cast<uint8_t>(rng() & 0x0Fu);
        const uint8_t hi = static_cast<uint8_t>(rng() & 0x0Fu);
        byte = static_cast<uint8_t>(lo | (hi << 4));
    }
    for (size_t i = 0; i < out.scale.size(); ++i) {
        out.scale[i] = f32_to_f16_bits(static_cast<float>(weight_scale(rng)));
        out.offset[i] = f32_to_f16_bits(static_cast<float>(zero_point(rng)));
    }
    out.view = FractionalMatrix{rows, cols, out.packed, out.scale, out.offset};
    return out;
}

struct CpuActivation {
    std::vector<float> scale;
    std::vector<int8_t> codes;
    std::vector<int32_t> sums;
};

CpuActivation cpu_quantize(const std::vector<float>& x, int64_t tokens, int64_t cols) {
    CpuActivation out;
    const int64_t groups = cols / kFractionalQ4GroupSize;
    out.scale.resize(static_cast<size_t>(tokens));
    out.codes.resize(static_cast<size_t>(tokens * cols));
    out.sums.resize(static_cast<size_t>(tokens * groups));
    for (int64_t t = 0; t < tokens; ++t) {
        const std::span<const float> row(x.data() + t * cols, static_cast<size_t>(cols));
        const ActivationQuantParams params = activation_quant_params(row);
        out.scale[static_cast<size_t>(t)] = params.scale;
        auto codes = std::span<int8_t>(out.codes.data() + t * cols, static_cast<size_t>(cols));
        (void)activation_quantize_token(row, params, codes);
        for (int64_t g = 0; g < groups; ++g) {
            out.sums[static_cast<size_t>(t * groups + g)] = w4a8_activation_sum(
                codes.subspan(static_cast<size_t>(g * kFractionalQ4GroupSize),
                              static_cast<size_t>(kFractionalQ4GroupSize)));
        }
    }
    return out;
}

// Same group identity as the kernels: y = s_a * sum_g s_w*(int_dot + o_w*sum_a).
std::vector<float> cpu_matmul(const FractionalMatrix& matrix, const CpuActivation& act,
                              int64_t tokens) {
    const int64_t rows = matrix.rows;
    const int64_t cols = matrix.cols;
    const int64_t groups = cols / kFractionalQ4GroupSize;
    std::vector<float> out(static_cast<size_t>(tokens * rows), 0.0f);
    for (int64_t t = 0; t < tokens; ++t) {
        const int8_t* codes = act.codes.data() + t * cols;
        const int32_t* sums = act.sums.data() + t * groups;
        for (int64_t row = 0; row < rows; ++row) {
            const uint8_t* row_codes = matrix.packed.data() + row * (cols / 2);
            float acc = 0.0f;
            for (int64_t g = 0; g < groups; ++g) {
                const int32_t dot = w4a8_group_int_dot_packed(
                    std::span<const uint8_t>(row_codes + g * (kFractionalQ4GroupSize / 2),
                                             kFractionalQ4GroupSize / 2),
                    std::span<const int8_t>(codes + g * kFractionalQ4GroupSize,
                                            kFractionalQ4GroupSize));
                acc += matrix.scale(row, g) *
                       (static_cast<float>(dot) + matrix.offset(row, g) * static_cast<float>(sums[g]));
            }
            out[static_cast<size_t>(t * rows + row)] = act.scale[static_cast<size_t>(t)] * acc;
        }
    }
    return out;
}

std::vector<float> make_activations(int64_t tokens, int64_t cols, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::vector<float> x(static_cast<size_t>(tokens * cols));
    for (auto& value : x) value = static_cast<float>(normal(rng));
    return x;
}

float max_abs(const std::vector<float>& v) {
    float worst = 0.0f;
    for (float value : v) worst = std::max(worst, std::fabs(value));
    return worst;
}

// ---------------------------------------------------------------------------
// W4A8 matmul parity
// ---------------------------------------------------------------------------
void test_activation_layout(int64_t tokens, int64_t cols, bool fused = false) {
    std::string error;
    const std::vector<float> x = make_activations(tokens, cols, 100 + cols);
    const CpuActivation reference = cpu_quantize(x, tokens, cols);

    int8_t* codes = static_cast<int8_t*>(
        alloc_device(static_cast<size_t>(tokens * cols), error, "codes"));
    int32_t* sums = static_cast<int32_t*>(
        alloc_device(static_cast<size_t>(tokens * (cols / 256) * sizeof(int32_t)), error, "sums"));
    uint16_t* scale = static_cast<uint16_t*>(
        alloc_device(static_cast<size_t>(tokens * sizeof(uint16_t)), error, "scale"));
    check(codes && sums && scale, "activation buffers allocated");
    if (!codes || !sums || !scale) return;

    float* x_dev = static_cast<float*>(
        alloc_device(x.size() * sizeof(float), error, "x"));
    check(copy_to_device(x_dev, x.data(), x.size() * sizeof(float), error, "upload x"), "upload x");
    if (fused) {
        quantize_activations_fused_test(nullptr, x_dev, tokens, cols,
                                        ActivationView{codes, sums, scale});
    } else {
        quantize_activations(nullptr, x_dev, tokens, cols, ActivationView{codes, sums, scale});
    }
    synchronize();

    std::vector<int8_t> host_codes(static_cast<size_t>(tokens * cols));
    std::vector<int32_t> host_sums(static_cast<size_t>(tokens * (cols / 256)));
    std::vector<uint16_t> host_scale(static_cast<size_t>(tokens));
    check(copy_to_host(host_codes.data(), codes, host_codes.size(), error, "download codes"), "download codes");
    check(copy_to_host(host_sums.data(), sums, host_sums.size() * sizeof(int32_t), error, "download sums"),
          "download sums");
    check(copy_to_host(host_scale.data(), scale, host_scale.size() * sizeof(uint16_t), error, "download scale"),
          "download scale");

    // The device codes use the internal interleaved layout: within each 8-column
    // slot the four even columns occupy bytes 0..3 and the four odd columns
    // bytes 4..7, so one uint2 load feeds both nibble halves of a weight word.
    // Undo the interleave before comparing against the natural-order reference.
    std::vector<int8_t> natural(host_codes.size());
    for (size_t slot = 0; slot < host_codes.size(); ++slot) {
        const size_t lane = slot & ~static_cast<size_t>(7);
        const size_t offset = slot & 7;
        const size_t source = offset < 4 ? lane + offset * 2 : lane + (offset - 4) * 2 + 1;
        natural[source] = host_codes[slot];
    }
    int64_t code_mismatch = 0;
    for (size_t i = 0; i < natural.size(); ++i) {
        if (natural[i] != reference.codes[i]) ++code_mismatch;
    }
    check(code_mismatch == 0, "GPU activation codes match the CPU reference (cols=" +
                                  std::to_string(cols) + ")");
    check(host_sums == reference.sums, "GPU group sums match the CPU reference");
    bool scale_equal = true;
    for (size_t t = 0; t < host_scale.size(); ++t) {
        scale_equal = scale_equal && f16_bits_to_f32(host_scale[t]) == reference.scale[t];
    }
    check(scale_equal, "GPU FP16 activation scale matches the CPU reference");

    free_device(x_dev);
    free_device(codes);
    free_device(sums);
    free_device(scale);
}

void test_matmul(int64_t rows, int64_t cols, int64_t tokens, bool exact = false) {
    std::string error;
    HostMatrix host = make_matrix(rows, cols, 900 + rows + cols);
    UploadedMatrix device;
    check(upload_matrix(device, host.view, error), "upload matrix: " + error);

    const std::vector<float> x = make_activations(tokens, cols, 700 + rows);
    const CpuActivation act = cpu_quantize(x, tokens, cols);
    const std::vector<float> expected = cpu_matmul(host.view, act, tokens);

    int8_t* codes = static_cast<int8_t*>(alloc_device(static_cast<size_t>(tokens * cols), error, "codes"));
    int32_t* sums = static_cast<int32_t*>(
        alloc_device(static_cast<size_t>(tokens * (cols / 256) * sizeof(int32_t)), error, "sums"));
    int8_t* hi = static_cast<int8_t*>(alloc_device(static_cast<size_t>(tokens * (cols / 2)), error, "hi"));
    int8_t* lo = static_cast<int8_t*>(alloc_device(static_cast<size_t>(tokens * (cols / 2)), error, "lo"));
    uint16_t* scale = static_cast<uint16_t*>(alloc_device(static_cast<size_t>(tokens * 2), error, "scale"));
    float* x_dev = static_cast<float*>(alloc_device(x.size() * sizeof(float), error, "x"));
    float* out = static_cast<float*>(alloc_device(expected.size() * sizeof(float), error, "out"));
    check(codes && hi && lo && sums && scale && x_dev && out, "matmul buffers allocated");
    if (!codes || !hi || !lo || !sums || !scale || !x_dev || !out) return;

    check(copy_to_device(x_dev, x.data(), x.size() * sizeof(float), error, "upload x"), "upload x");
    const ActivationView device_act{codes, sums, scale, hi, lo};
    quantize_activations(nullptr, x_dev, tokens, cols, device_act);
    w4a8_matmul(nullptr, device.view, device_act, tokens, out);
    synchronize();

    std::vector<float> actual(expected.size());
    check(copy_to_host(actual.data(), out, actual.size() * sizeof(float), error, "download out"),
          "download matmul result");
    const float scale_ref = max_abs(expected);
    float worst = 0.0f;
    for (size_t i = 0; i < expected.size(); ++i) {
        worst = std::max(worst, std::fabs(expected[i] - actual[i]));
    }
    const float relative = scale_ref > 0.0f ? worst / scale_ref : worst;
    std::printf("matmul %lldx%lld tokens=%lld: max|diff|=%.3g (rel %.2g)\n",
                static_cast<long long>(rows), static_cast<long long>(cols),
                static_cast<long long>(tokens), static_cast<double>(worst),
                static_cast<double>(relative));
    check(relative < 5e-4f, "W4A8 matmul matches the CPU group identity");

    if (exact) {
        check(std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(float)) == 0,
              "W4A8 WMMA matches CPU group identity bit for bit");
    }

    // GEMV and GEMM must agree on the first token when both paths are exercised.
    if (tokens > 1) {
        float* single = static_cast<float*>(alloc_device(static_cast<size_t>(rows) * sizeof(float),
                                                         error, "single"));
        check(single != nullptr, "gemv output allocated");
        if (single != nullptr) {
            w4a8_gemv(nullptr, device.view, device_act, single);
            synchronize();
            std::vector<float> gemv(static_cast<size_t>(rows));
            check(copy_to_host(gemv.data(), single, gemv.size() * sizeof(float), error, "download gemv"),
                  "download gemv result");
            float gemv_worst = 0.0f;
            for (int64_t row = 0; row < rows; ++row) {
                gemv_worst = std::max(gemv_worst, std::fabs(gemv[static_cast<size_t>(row)] -
                                                           actual[static_cast<size_t>(row)]));
            }
            std::printf("  gemv vs gemm row-0 max|diff|=%.3g\n", static_cast<double>(gemv_worst));
            check(gemv_worst <= 1e-3f * std::max(1.0f, scale_ref), "GEMV and GEMM agree");
            if (exact) {
                check(std::memcmp(gemv.data(), actual.data(), gemv.size() * sizeof(float)) == 0,
                      "W4A8 GEMV and GEMM agree bit for bit");
            }
            free_device(single);
        }
    }

    free_device(x_dev);
    free_device(codes);
    free_device(hi);
    free_device(lo);
    free_device(sums);
    free_device(scale);
    free_device(out);
    free_matrix(device);
}

// ---------------------------------------------------------------------------
// Graph parity (CPU oracle vs GPU executor)
// ---------------------------------------------------------------------------
struct GraphPair {
    GlimmerWeights weights;
    GlimmerKvCache cpu_cache;
    Model* model = nullptr;
    Cache* cache = nullptr;
};

bool make_graph(const GlimmerConfig& cfg, int64_t capacity, uint64_t seed, GraphPair& pair) {
    std::string error;
    pair.weights = make_synthetic_glimmer_weights(cfg, seed);
    if (!pair.weights.validate(error)) {
        std::printf("FAIL weights: %s\n", error.c_str());
        return false;
    }
    if (!pair.cpu_cache.init(cfg, capacity, error)) {
        std::printf("FAIL cpu cache: %s\n", error.c_str());
        return false;
    }
    pair.model = create_model(pair.weights, error);
    if (pair.model == nullptr) {
        std::printf("FAIL gpu model: %s\n", error.c_str());
        return false;
    }
    pair.cache = create_cache(cfg, capacity, error);
    if (pair.cache == nullptr) {
        std::printf("FAIL gpu cache: %s\n", error.c_str());
        return false;
    }
    return true;
}

void test_graph_parity() {
    const GlimmerConfig cfg = synthetic_glimmer_config();
    GraphPair pair;
    if (!make_graph(cfg, 64, 1234, pair)) {
        ++g_failures;
        return;
    }
    std::printf("gpu model bytes = %.1f MiB, kv cache bytes = %.1f KiB (cpu %.1f KiB)\n",
                static_cast<double>(model_bytes(*pair.model)) / (1024.0 * 1024.0),
                static_cast<double>(cache_bytes(*pair.cache)) / 1024.0,
                static_cast<double>(pair.cpu_cache.bytes()) / 1024.0);
    check(cache_bytes(*pair.cache) == pair.cpu_cache.bytes(),
          "GPU KV cache footprint matches the CPU layout");

    std::vector<int32_t> tokens{3, 17, 42, 8, 99, 200};

    std::vector<float> cpu_logits(tokens.size() * static_cast<size_t>(cfg.vocab), 0.0f);
    std::string error;
    check(glimmer_forward_cpu(pair.weights, pair.cpu_cache, tokens, 0, cpu_logits, error),
          "cpu forward: " + error);

    std::vector<float> gpu_logits(cpu_logits.size(), 0.0f);
    check(forward(*pair.model, *pair.cache, tokens, 0, 0, gpu_logits, error),
          "gpu forward: " + error);

    float worst = 0.0f;
    for (size_t i = 0; i < cpu_logits.size(); ++i) {
        worst = std::max(worst, std::fabs(cpu_logits[i] - gpu_logits[i]));
    }
    const float reference = max_abs(cpu_logits);
    std::printf("graph parity (6 tokens): max|diff|=%.3g (reference %.3g)\n",
                static_cast<double>(worst), static_cast<double>(reference));
    check(worst <= 5e-3f * std::max(1.0f, reference), "GPU graph matches the CPU oracle");
    check(max_abs(gpu_logits) <= cfg.logit_softcap + 1e-3f, "GPU softcap bounds the logits");

    // Only the last row of a 1-row lm_head call must match the full-logits run.
    GlimmerKvCache tail_cpu;
    check(tail_cpu.init(cfg, 64, error), "tail cpu cache");
    std::vector<float> tail_cpu_logits(cpu_logits.size(), 0.0f);
    check(glimmer_forward_cpu(pair.weights, tail_cpu, tokens, 0, tail_cpu_logits, error),
          "cpu tail forward");
    Cache* tail_cache = create_cache(cfg, 64, error);
    check(tail_cache != nullptr, "tail gpu cache");
    std::vector<float> gpu_tail(static_cast<size_t>(cfg.vocab), 0.0f);
    check(forward(*pair.model, *tail_cache, tokens, 0, 1, gpu_tail, error), "gpu tail forward");
    float tail_worst = 0.0f;
    for (int64_t i = 0; i < cfg.vocab; ++i) {
        const size_t index = static_cast<size_t>((tokens.size() - 1) * cfg.vocab + i);
        tail_worst = std::max(tail_worst,
                              std::fabs(tail_cpu_logits[index] - gpu_tail[static_cast<size_t>(i)]));
    }
    std::printf("last-row lm_head max|diff|=%.3g\n", static_cast<double>(tail_worst));
    check(tail_worst <= 5e-3f * std::max(1.0f, reference), "single-row lm_head matches the full run");
    destroy_cache(tail_cache);

    destroy_cache(pair.cache);
    destroy_model(pair.model);
}

void test_graph_incremental() {
    const GlimmerConfig cfg = synthetic_glimmer_config();
    GraphPair pair;
    if (!make_graph(cfg, 64, 4321, pair)) {
        ++g_failures;
        return;
    }
    std::string error;
    std::vector<int32_t> tokens;
    for (int32_t i = 0; i < 10; ++i) tokens.push_back(50 + i);
    std::vector<float> batched(tokens.size() * static_cast<size_t>(cfg.vocab), 0.0f);
    check(forward(*pair.model, *pair.cache, tokens, 0, 0, batched, error), "gpu batched forward: " + error);

    destroy_cache(pair.cache);
    pair.cache = create_cache(cfg, 64, error);
    check(pair.cache != nullptr, "step gpu cache");
    std::vector<float> step(static_cast<size_t>(cfg.vocab), 0.0f);
    for (int64_t t = 0; t < static_cast<int64_t>(tokens.size()); ++t) {
        const std::vector<int32_t> one{tokens[static_cast<size_t>(t)]};
        check(forward(*pair.model, *pair.cache, one, t, 1, step, error),
              "gpu incremental forward: " + error);
    }
    float worst = 0.0f;
    for (int64_t i = 0; i < cfg.vocab; ++i) {
        const size_t index = static_cast<size_t>((tokens.size() - 1) * cfg.vocab + i);
        worst = std::max(worst, std::fabs(batched[index] - step[static_cast<size_t>(i)]));
    }
    std::printf("gpu incremental vs batched max|diff|=%.3g\n", static_cast<double>(worst));
    check(worst <= 5e-3f, "GPU incremental decode matches a batched prefill");

    destroy_cache(pair.cache);
    destroy_model(pair.model);
}

void test_graph_ring_wrap() {
    // No global layers, so the comparison isolates the BF16 ring wrap.
    GlimmerConfig cfg = synthetic_glimmer_config();
    cfg.global_layer_period = 1000;
    GraphPair pair;
    if (!make_graph(cfg, 32, 777, pair)) {
        ++g_failures;
        return;
    }
    std::string error;
    std::vector<int32_t> tokens;
    for (int32_t i = 0; i < 12; ++i) tokens.push_back(60 + i);
    std::vector<float> full(tokens.size() * static_cast<size_t>(cfg.vocab), 0.0f);
    check(glimmer_forward_cpu(pair.weights, pair.cpu_cache, tokens, 0, full, error), "ring cpu forward");
    std::vector<float> gpu_full(full.size(), 0.0f);
    check(forward(*pair.model, *pair.cache, tokens, 0, 0, gpu_full, error), "ring gpu forward");

    float worst = 0.0f;
    for (size_t i = 0; i < full.size(); ++i) worst = std::max(worst, std::fabs(full[i] - gpu_full[i]));
    std::printf("ring wrap gpu vs cpu max|diff|=%.3g\n", static_cast<double>(worst));
    check(worst <= 5e-3f * std::max(1.0f, max_abs(full)), "GPU ring wrap matches the CPU oracle");

    destroy_cache(pair.cache);
    destroy_model(pair.model);
}

void test_verify_and_rollback() {
    GlimmerConfig cfg = synthetic_glimmer_config();
    cfg.global_layer_period = 2; // mix global and sliding-window layers
    cfg.slack_rows = 32;         // room for a full block plus the prompt
    GraphPair pair;
    if (!make_graph(cfg, 64, 2468, pair)) {
        ++g_failures;
        return;
    }
    std::string error;
    const int64_t hidden = cfg.hidden;
    const int64_t vocab = cfg.vocab;

    std::vector<int32_t> prompt;
    for (int32_t i = 0; i < 5; ++i) prompt.push_back(11 + i);
    std::vector<int32_t> block;
    for (int32_t i = 0; i < 8; ++i) block.push_back(120 + i);
    const int64_t start = static_cast<int64_t>(prompt.size());

    // (a) tap rows: the device taps must match the CPU oracle.
    const std::vector<int64_t> taps{1, 2, 3};
    const int64_t tap_count = static_cast<int64_t>(taps.size());
    std::vector<int32_t> tap_tokens = prompt;
    tap_tokens.insert(tap_tokens.end(), block.begin(), block.end());
    std::vector<float> cpu_logits(tap_tokens.size() * static_cast<size_t>(vocab), 0.0f);
    std::vector<float> cpu_taps(tap_tokens.size() * static_cast<size_t>(tap_count * hidden), 0.0f);
    GlimmerTapOutput tap_view{std::span<const int64_t>(taps), cpu_taps};
    check(glimmer_forward_cpu_taps(pair.weights, pair.cpu_cache, tap_tokens, 0, cpu_logits, tap_view,
                                   error),
          "tap cpu forward: " + error);

    std::vector<float> gpu_logits(cpu_logits.size(), 0.0f);
    std::vector<float> gpu_taps(cpu_taps.size(), 0.0f);
    VerifyOptions opts;
    opts.tap_layers = std::span<const int64_t>(taps);
    opts.tap_rows = gpu_taps;
    check(forward_verify(*pair.model, *pair.cache, tap_tokens, 0, 0, gpu_logits, opts, error),
          "tap gpu forward: " + error);
    float tap_worst = 0.0f;
    for (size_t i = 0; i < cpu_taps.size(); ++i) {
        tap_worst = std::max(tap_worst, std::fabs(cpu_taps[i] - gpu_taps[i]));
    }
    const float tap_reference = max_abs(cpu_taps);
    std::printf("tap parity (%lld rows x %lld taps): max|diff|=%.3g (reference %.3g)\n",
                static_cast<long long>(tap_tokens.size()), static_cast<long long>(tap_count),
                static_cast<double>(tap_worst), static_cast<double>(tap_reference));
    check(tap_worst <= 5e-3f * std::max(1.0f, tap_reference), "GPU taps match the CPU oracle");

    destroy_cache(pair.cache);
    destroy_model(pair.model);

    // (b) a committed block must leave the same cache state as row-by-row decoding.
    GraphPair a;
    GraphPair b;
    if (!make_graph(cfg, 64, 2468, a) || !make_graph(cfg, 64, 2468, b)) {
        ++g_failures;
        return;
    }
    std::vector<float> block_logits(block.size() * static_cast<size_t>(vocab), 0.0f);
    VerifyOptions full;
    check(forward_verify(*a.model, *a.cache, prompt, 0, -1, {}, full, error),
          "prompt forward a");
    check(forward_verify(*a.model, *a.cache, block, start, 0, block_logits, full, error),
          "block forward a");

    check(forward_verify(*b.model, *b.cache, prompt, 0, -1, {}, full, error),
          "prompt forward b");
    std::vector<float> step_logits(static_cast<size_t>(vocab), 0.0f);
    for (int64_t t = 0; t < static_cast<int64_t>(block.size()); ++t) {
        const std::vector<int32_t> one{block[static_cast<size_t>(t)]};
        check(forward_verify(*b.model, *b.cache, one, start + t, 1, step_logits, full, error),
              "step forward b");
    }
    float block_worst = 0.0f;
    for (int64_t i = 0; i < vocab; ++i) {
        block_worst = std::max(block_worst,
                               std::fabs(block_logits[static_cast<size_t>((block.size() - 1) * vocab + i)] -
                                         step_logits[static_cast<size_t>(i)]));
    }
    std::printf("verify block vs stepwise max|diff|=%.3g\n", static_cast<double>(block_worst));
    check(block_worst <= 5e-3f, "a committed verify block matches stepwise decoding");

    // The cache must also agree on the next token.
    const std::vector<int32_t> probe{7};
    std::vector<float> probe_a(static_cast<size_t>(vocab), 0.0f);
    std::vector<float> probe_b(static_cast<size_t>(vocab), 0.0f);
    const int64_t probe_position = start + static_cast<int64_t>(block.size());
    check(forward_verify(*a.model, *a.cache, probe, probe_position, 1, probe_a, full, error),
          "probe forward a");
    check(forward_verify(*b.model, *b.cache, probe, probe_position, 1, probe_b, full, error),
          "probe forward b");
    float probe_worst = 0.0f;
    for (int64_t i = 0; i < vocab; ++i) {
        probe_worst = std::max(probe_worst, std::fabs(probe_a[static_cast<size_t>(i)] -
                                                     probe_b[static_cast<size_t>(i)]));
    }
    check(probe_worst <= 5e-3f, "the committed block leaves an identical cache");
    destroy_cache(a.cache);
    destroy_model(a.model);
    destroy_cache(b.cache);
    destroy_model(b.model);

    // (c) partial commit: only the first `commit` rows may survive.
    GraphPair rejected;
    GraphPair committed;
    if (!make_graph(cfg, 64, 2468, rejected) || !make_graph(cfg, 64, 2468, committed)) {
        ++g_failures;
        return;
    }
    const int64_t keep = 3;
    check(forward_verify(*rejected.model, *rejected.cache, prompt, 0, -1, {}, full, error),
          "prompt forward rejected");
    check(forward_verify(*committed.model, *committed.cache, prompt, 0, -1, {}, full, error),
          "prompt forward committed");
    VerifyOptions partial;
    partial.commit_rows = keep;
    std::vector<float> reject_logits(block.size() * static_cast<size_t>(vocab), 0.0f);
    check(forward_verify(*rejected.model, *rejected.cache, block, start, 0, reject_logits, partial,
                         error),
          "partial commit forward");
    std::vector<float> keep_logits(static_cast<size_t>(keep * vocab), 0.0f);
    check(forward_verify(*committed.model, *committed.cache,
                         std::span<const int32_t>(block.data(), static_cast<size_t>(keep)), start, 0,
                         keep_logits, full, error),
          "kept rows forward");
    float keep_worst = 0.0f;
    for (size_t i = 0; i < keep_logits.size(); ++i) {
        keep_worst = std::max(keep_worst, std::fabs(reject_logits[i] - keep_logits[i]));
    }
    check(keep_worst <= 5e-3f, "a partially committed block keeps the committed logits");

    std::vector<float> tail_a(static_cast<size_t>(vocab), 0.0f);
    std::vector<float> tail_b(static_cast<size_t>(vocab), 0.0f);
    check(forward_verify(*rejected.model, *rejected.cache, probe, start + keep, 1, tail_a, full,
                         error),
          "tail forward rejected");
    check(forward_verify(*committed.model, *committed.cache, probe, start + keep, 1, tail_b, full,
                         error),
          "tail forward committed");
    float tail_worst = 0.0f;
    for (int64_t i = 0; i < vocab; ++i) {
        tail_worst = std::max(tail_worst, std::fabs(tail_a[static_cast<size_t>(i)] -
                                                    tail_b[static_cast<size_t>(i)]));
    }
    std::printf("partial commit rollback max|diff|=%.3g\n", static_cast<double>(tail_worst));
    check(tail_worst <= 5e-3f, "rejected rows are rolled back exactly");
    destroy_cache(rejected.cache);
    destroy_model(rejected.model);
    destroy_cache(committed.cache);
    destroy_model(committed.model);
}

// ---------------------------------------------------------------------------
// Long-context global attention: grid-level Split-KV decode/verify and the WMMA
// tiled prefill, both checked against the scalar kernel on the same KV bytes.
// A cache whose capacity stays below the Split-KV threshold keeps the scalar
// path, so the two caches hold identical packed rows and only the attention
// kernel differs.
// ---------------------------------------------------------------------------
void test_attention_long_context() {
    GlimmerConfig cfg = synthetic_glimmer_config();
    cfg.layers = 1;
    cfg.global_layer_period = 1;
    cfg.q_heads = 32;
    cfg.kv_heads = 2;
    cfg.head_dim = 128;
    cfg.global_kv_group = 32;
    cfg.hidden = 512;
    cfg.intermediate = 512;
    cfg.sliding_window = 8;
    cfg.slack_rows = 8;
    std::string error;
    check(cfg.validate(error), "long-context attention config: " + error);
    const int64_t keys = 4096;
    Cache* wide = create_cache(cfg, 16384, error);
    Cache* ref = create_cache(cfg, keys, error);
    check(wide != nullptr && ref != nullptr, "long-context attention caches: " + error);
    if (wide == nullptr || ref == nullptr) {
        destroy_cache(wide);
        destroy_cache(ref);
        ++g_failures;
        return;
    }

    const int64_t kw = cfg.kv_width();
    const int64_t aw = cfg.attn_width();
    std::mt19937 rng(0x51ed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> k(static_cast<size_t>(keys * kw));
    std::vector<float> v(static_cast<size_t>(keys * kw));
    std::vector<float> q(static_cast<size_t>(keys * aw));
    for (float& x : k) x = dist(rng);
    for (float& x : v) x = dist(rng);
    for (float& x : q) x = dist(rng);

    float* dk = nullptr;
    float* dv = nullptr;
    float* dq = nullptr;
    float* out_a = nullptr;
    float* out_b = nullptr;
    const size_t bytes_kv = static_cast<size_t>(keys * kw) * sizeof(float);
    const size_t bytes_q = static_cast<size_t>(keys * aw) * sizeof(float);
    const size_t bytes_out = bytes_q;
    check(hipMalloc(&dk, bytes_kv) == hipSuccess && hipMalloc(&dv, bytes_kv) == hipSuccess &&
              hipMalloc(&dq, bytes_q) == hipSuccess &&
              hipMalloc(&out_a, bytes_out) == hipSuccess &&
              hipMalloc(&out_b, bytes_out) == hipSuccess,
          "long-context attention buffers allocated");
    check(hipMemcpy(dk, k.data(), bytes_kv, hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(dv, v.data(), bytes_kv, hipMemcpyHostToDevice) == hipSuccess &&
              hipMemcpy(dq, q.data(), bytes_q, hipMemcpyHostToDevice) == hipSuccess,
          "long-context attention buffers uploaded");
    kv_store(0, *wide, 0, 0, keys, dk, dv);
    kv_store(0, *ref, 0, 0, keys, dk, dv);
    check(hipDeviceSynchronize() == hipSuccess, "long-context kv store");

    float* dq1 = nullptr;
    check(hipMalloc(&dq1, static_cast<size_t>(aw) * sizeof(float)) == hipSuccess,
          "long-context single-row buffer allocated");
    auto run = [&](int64_t start, int64_t tokens, float tolerance, const char* label,
                   Cache* exact = nullptr) {
        const size_t rows = static_cast<size_t>(tokens * aw);
        check(hipMemcpy(dq, q.data() + static_cast<size_t>(start * aw), rows * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              std::string(label) + ": upload q");
        attention(0, exact ? *exact : *wide, 0, dq, start, tokens, out_a);
        setenv("UKA_GLIMMER_ATTN_FAST", "0", 1);
        attention(0, exact ? *exact : *ref, 0, dq, start, tokens, out_b);
        unsetenv("UKA_GLIMMER_ATTN_FAST");
        std::vector<float> a(rows);
        std::vector<float> b(rows);
        check(hipMemcpy(a.data(), out_a, rows * sizeof(float), hipMemcpyDeviceToHost) ==
                      hipSuccess &&
                  hipMemcpy(b.data(), out_b, rows * sizeof(float), hipMemcpyDeviceToHost) ==
                      hipSuccess,
              std::string(label) + ": download");
        float worst = 0.0f;
        float scale = 1.0f;
        for (size_t i = 0; i < rows; ++i) {
            worst = std::max(worst, std::fabs(a[i] - b[i]));
            scale = std::max(scale, std::fabs(b[i]));
        }
        std::printf("long-context attention %s (start %lld, rows %lld): max|diff|=%.3g (%.3g)\n",
                    label, static_cast<long long>(start), static_cast<long long>(tokens),
                    static_cast<double>(worst), static_cast<double>(worst / scale));
        check(worst <= tolerance * scale, std::string(label) + " matches the scalar attention");
        if (exact) {
            check(std::memcmp(a.data(), b.data(), rows * sizeof(float)) == 0,
                  std::string(label) + " matches the scalar attention bit for bit");
        }
    };

    // Compare to one-token dispatches. In particular, the early rows in
    // the block do not see the final row's Split-KV partition boundaries.
    auto verify_rows = [&](Cache& cache, int64_t start, int64_t tokens, const char* label) {
        const size_t rows = static_cast<size_t>(tokens * aw);
        const size_t bytes = rows * sizeof(float);
        check(hipMemcpy(dq, q.data() + start * aw, bytes, hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemset(out_a, 0xff, bytes) == hipSuccess &&
                  hipMemset(out_b, 0, bytes) == hipSuccess,
              "prepare independent attention rows");
        uka::glimmer::gpu::detail::verify_attention(0, cache, 0, dq, start, tokens, out_a);
        for (int64_t t = 0; t < tokens; ++t)
            attention(0, cache, 0, dq + t * aw, start + t, 1, out_b + t * aw);
        std::vector<float> a(rows), b(rows);
        check(hipGetLastError() == hipSuccess &&
                  hipMemcpy(a.data(), out_a, bytes, hipMemcpyDeviceToHost) == hipSuccess &&
                  hipMemcpy(b.data(), out_b, bytes, hipMemcpyDeviceToHost) == hipSuccess,
              "download independent attention rows");
        check(std::memcmp(a.data(), b.data(), bytes) == 0 &&
                  std::all_of(a.begin(), a.end(), [](float x) { return std::isfinite(x); }),
              std::string(label) + " matches separate decode rows bit for bit");
    };
    verify_rows(*ref, 413, 4, "global verify");
    verify_rows(*wide, 0, 2, "empty split verify");
    verify_rows(*wide, 1022, 4, "wave split verify");
    verify_rows(*wide, 2110, 4, "paired full tile and split tail");
    setenv("UKA_GLIMMER_ATTN_SPLITS", "13", 1);
    verify_rows(*wide, 1545, 4, "custom split count");
    unsetenv("UKA_GLIMMER_ATTN_SPLITS");
    verify_rows(*wide, 3965, 16, "long split verify");
    setenv("UKA_GLIMMER_GLOBAL_8LANE", "1", 1);
    verify_rows(*wide, 2046, 8, "eight-lane split verify");
    unsetenv("UKA_GLIMMER_GLOBAL_8LANE");
    setenv("UKA_GLIMMER_ATTN_FAST", "0", 1);
    verify_rows(*wide, 111, 8, "scalar verify");
    unsetenv("UKA_GLIMMER_ATTN_FAST");

    // Use the same cache with and without vector loads. Keep global rows below
    // the WMMA threshold. Exercise both empty splits and partial final batches.
    run(0, 1, 0.0f, "global first key", ref);
    run(413, 1, 0.0f, "global decode", ref);
    run(513, 33, 0.0f, "global prefill", ref);
    GlimmerConfig local = cfg;
    local.global_layer_period = 2;
    local.sliding_window = 131;
    local.slack_rows = 64;
    Cache* ring = create_cache(local, keys, error);
    check(ring != nullptr, "sliding-window attention cache: " + error);
    if (ring) {
        // One full turn, starting off the slot boundary. Every row in each
        // query window is still live, including the keys across the wrap.
        kv_store(0, *ring, 0, 117, local.ring_slots(), dk, dv);
        run(275, 37, 0.0f, "sliding prefill wrap", ring);
        run(311, 1, 0.0f, "sliding decode wrap", ring);
        verify_rows(*ring, 296, 16, "sliding verify wrap");
        destroy_cache(ring);
    }

    // The PCLQ prefill kernel shares softmax weights across eight heads.
    // Cross the ring boundary with both full and partial key tiles.
    local.sliding_window = 2048;
    local.slack_rows = 1024;
    ring = create_cache(local, keys, error);
    check(ring != nullptr, "PCLQ prefill ring: " + error);
    if (ring) {
        kv_store(0, *ring, 0, 117, local.ring_slots(), dk, dv);
        for (int64_t count : {513, 1024}) {
            const size_t rows = static_cast<size_t>(count * aw);
            check(hipMemset(out_b, 0xff, rows * sizeof(float)) == hipSuccess,
                  "poison PCLQ attention rows");
            attention(0, *ring, 0, dq, 2165, count, out_a);
            uka::glimmer::gpu::detail::pclq_attention(0, *ring, 0, dq, 2165, count, out_b, nullptr);
            std::vector<float> a(rows), b(rows);
            check(hipGetLastError() == hipSuccess &&
                      hipMemcpy(a.data(), out_a, rows * sizeof(float), hipMemcpyDeviceToHost) ==
                          hipSuccess &&
                      hipMemcpy(b.data(), out_b, rows * sizeof(float), hipMemcpyDeviceToHost) ==
                          hipSuccess &&
                      std::memcmp(a.data(), b.data(), rows * sizeof(float)) == 0 &&
                      std::all_of(a.begin(), a.end(), [](float x) { return std::isfinite(x); }),
                  "PCLQ sliding prefill matches vector attention bit for bit");
        }
        destroy_cache(ring);
    }

    // Split-KV decode: a short prefix (most splits empty) and the full cache.
    // The reference cache holds exactly `keys` rows, so the last legal position
    // is keys - 1.
    run(100, 1, 2e-3f, "split-kv decode short");
    run(keys - 1, 1, 2e-3f, "split-kv decode 4096");
    // Split-KV verify rows.
    run(keys - 16, 16, 2e-3f, "split-kv verify 16");
    // WMMA tiled prefill: one row tile, then two row tiles and four head tiles.
    run(keys - 32, 32, 5e-3f, "wmma prefill 32");
    run(keys - 64, 64, 5e-3f, "wmma prefill 64");
    // Compare the packed path with the original WMMA operands, including a
    // final half tile. The unused output rows supply two disjoint workspaces.
    {
        int device = 0;
        hipDeviceProp_t props{};
        check(hipGetDevice(&device) == hipSuccess &&
                  hipGetDeviceProperties(&props, device) == hipSuccess,
              "packed attention device");
        const bool gfx12 = std::strncmp(props.gcnArchName, "gfx12", 5) == 0;
        constexpr int64_t tokens = 128;
        const size_t rows = static_cast<size_t>(tokens * aw);
        const size_t slots = static_cast<size_t>(keys * kw / 2);
        check((rows + slots) * sizeof(float) <= bytes_out, "packed attention workspace");
        for (int64_t start : {keys - tokens, keys - tokens - 16}) {
            const std::span<float> tmp_k(out_a + rows, slots), tmp_v(out_b + rows, slots);
            check(hipMemcpy(dq, q.data() + start * aw, rows * sizeof(float),
                            hipMemcpyHostToDevice) == hipSuccess,
                  "packed attention query upload");
            attention(0, *wide, 0, dq, start, tokens, out_a);
            auto packed = [&](size_t size) {
                return uka::glimmer::gpu::detail::packed_attention(
                    0, *wide, 0, dq, start, tokens, out_b, tmp_k.first(size), tmp_v);
            };
            check(!packed(slots - 1), "packed attention rejects short workspace");
            const bool launched = packed(slots);
            check(launched == gfx12, "packed attention device gate");
            if (!launched) continue;
            std::vector<float> a(rows), b(rows);
            check(hipMemcpy(a.data(), out_a, rows * sizeof(float), hipMemcpyDeviceToHost) ==
                          hipSuccess &&
                      hipMemcpy(b.data(), out_b, rows * sizeof(float), hipMemcpyDeviceToHost) ==
                          hipSuccess &&
                      std::memcmp(a.data(), b.data(), rows * sizeof(float)) == 0,
                  "packed global prefill matches WMMA bit for bit");
            check(hipMemset(out_b, 0xff, rows * sizeof(float)) == hipSuccess &&
                      uka::glimmer::gpu::detail::packed_attention(
                          0, *wide, 0, dq, start, tokens, out_b, tmp_k, tmp_v, true) &&
                      hipGetLastError() == hipSuccess &&
                      hipMemcpy(b.data(), out_b, rows * sizeof(float), hipMemcpyDeviceToHost) ==
                          hipSuccess &&
                      std::memcmp(a.data(), b.data(), rows * sizeof(float)) == 0 &&
                      std::all_of(a.begin(), a.end(), [](float x) { return std::isfinite(x); }),
                  "PCLQ wave prefill matches original WMMA bit for bit");
        }
    }
    // WMMA prefill against the Split-KV path row by row: both are new code, so a
    // shared mistake would not show up in the comparisons above.
    {
        const int64_t tokens = 32;
        const int64_t start = keys - tokens;
        const size_t rows = static_cast<size_t>(tokens * aw);
        check(hipMemcpy(dq, q.data() + static_cast<size_t>(start * aw), rows * sizeof(float),
                        hipMemcpyHostToDevice) == hipSuccess,
              "wmma self-check: upload q");
        attention(0, *wide, 0, dq, start, tokens, out_a);
        std::vector<float> block(rows);
        check(hipMemcpy(block.data(), out_a, rows * sizeof(float), hipMemcpyDeviceToHost) ==
                  hipSuccess,
              "wmma self-check: download");
        float worst = 0.0f;
        float scale = 1.0f;
        std::vector<float> one(static_cast<size_t>(aw));
        for (int64_t t = 0; t < tokens; ++t) {
            check(hipMemcpy(dq1, q.data() + static_cast<size_t>((start + t) * aw),
                            static_cast<size_t>(aw) * sizeof(float), hipMemcpyHostToDevice) ==
                      hipSuccess,
                  "wmma self-check: row upload");
            attention(0, *wide, 0, dq1, start + t, 1, out_b);
            check(hipMemcpy(one.data(), out_b, static_cast<size_t>(aw) * sizeof(float),
                            hipMemcpyDeviceToHost) == hipSuccess,
                  "wmma self-check: row download");
            for (int64_t i = 0; i < aw; ++i) {
                worst = std::max(worst, std::fabs(one[static_cast<size_t>(i)] -
                                                  block[static_cast<size_t>(t * aw + i)]));
                scale = std::max(scale, std::fabs(block[static_cast<size_t>(t * aw + i)]));
            }
        }
        std::printf("long-context attention wmma vs split-kv rows: max|diff|=%.3g (%.3g)\n",
                    static_cast<double>(worst), static_cast<double>(worst / scale));
        check(worst <= 5e-3f * scale, "WMMA prefill agrees with the Split-KV decode rows");
    }

    // Cost of one decode step of this layer, so the split-KV kernel can be
    // compared against the per-token budget of the real model.
    {
        const int64_t start = keys - 1;
        const int rounds = 200;
        attention(0, *wide, 0, dq1, start, 1, out_a);
        check(hipDeviceSynchronize() == hipSuccess, "split-kv timing warmup");
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < rounds; ++i) {
            attention(0, *wide, 0, dq1, start, 1, out_a);
        }
        check(hipDeviceSynchronize() == hipSuccess, "split-kv timing sync");
        const double us = std::chrono::duration<double, std::micro>(
                              std::chrono::steady_clock::now() - t0)
                              .count() /
                          rounds;
        std::printf("long-context attention split-kv decode cost: %.1f us per layer "
                    "for %lld keys (%.1f us per 1M keys)\n",
                    us, static_cast<long long>(keys), us * 1048576.0 / static_cast<double>(keys));
    }

    // Split-count scaling on a full 1M-row cache: the decode kernel is latency
    // bound, so the number of blocks per CU is what decides the cost.
    {
        const int64_t big = 1048576;
        Cache* huge = create_cache(cfg, big, error);
        check(huge != nullptr, "split-kv scaling cache: " + error);
        if (huge != nullptr) {
            for (int64_t off = 0; off < big; off += keys) {
                const int64_t rows = std::min<int64_t>(keys, big - off);
                kv_store(0, *huge, 0, off, rows, dk, dv);
            }
            check(hipDeviceSynchronize() == hipSuccess, "split-kv scaling kv store");
            const int rounds = 20;
            for (int splits : {16, 32, 64, 128}) {
                char value[8];
                std::snprintf(value, sizeof(value), "%d", splits);
                setenv("UKA_GLIMMER_ATTN_SPLITS", value, 1);
                attention(0, *huge, 0, dq1, big - 1, 1, out_a);
                check(hipDeviceSynchronize() == hipSuccess, "split-kv scaling warmup");
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < rounds; ++i) {
                    attention(0, *huge, 0, dq1, big - 1, 1, out_a);
                }
                check(hipDeviceSynchronize() == hipSuccess, "split-kv scaling sync");
                const double us = std::chrono::duration<double, std::micro>(
                                      std::chrono::steady_clock::now() - t0)
                                      .count() /
                                  rounds;
                std::printf("split-kv 1M keys, %3d splits: %8.1f us per layer "
                            "(x13 layers = %6.1f ms per token)\n",
                            splits, us, us * 13.0 / 1000.0);
                unsetenv("UKA_GLIMMER_ATTN_SPLITS");
            }
            destroy_cache(huge);
        }
    }

    (void)hipFree(dq1);
    (void)hipFree(dk);
    (void)hipFree(dv);
    (void)hipFree(dq);
    (void)hipFree(out_a);
    (void)hipFree(out_b);
    destroy_cache(wide);
    destroy_cache(ref);
}

// ---------------------------------------------------------------------------
// DFlash-2 drafter parity (append-context trunk, block proposal, selector)
// ---------------------------------------------------------------------------
void test_drafter_parity() {
    std::string error;
    const DrafterConfig dcfg = synthetic_drafter_config();
    const GlimmerConfig cfg = synthetic_glimmer_config();
    DrafterWeights dweights = make_synthetic_drafter_weights(dcfg, 0x51ed);
    check(dweights.validate(error), "synthetic drafter weights validate: " + error);

    GlimmerWeights target = make_synthetic_glimmer_weights(cfg, 0x99);
    Model* model = create_model(target, error);
    check(model != nullptr, "drafter target model: " + error);
    if (model == nullptr) return;

    // Keep the window tiny and move it beyond the per-block LDS limit
    // that a score array sized to the entire prefix would exceed.
    constexpr int64_t prefix = 16384;
    const int64_t capacity = prefix + 64;
    DrafterKvCache cpu_cache;
    check(cpu_cache.init(dcfg, capacity, error), "drafter cpu cache: " + error);
    Drafter* drafter = create_drafter(dweights, error);
    check(drafter != nullptr, "create drafter: " + error);
    DrafterCache* cache = create_drafter_cache(dcfg, capacity, error);
    check(cache != nullptr, "create drafter cache: " + error);
    if (drafter == nullptr || cache == nullptr) {
        destroy_drafter(drafter);
        destroy_drafter_cache(cache);
        destroy_model(model);
        return;
    }

    // Context taps: [row][tap][hidden], a small normal-ish spread.
    const int64_t rows = 9;
    std::vector<float> taps(static_cast<size_t>(rows * dcfg.feature_width()));
    std::mt19937_64 rng(7);
    std::normal_distribution<double> dist(0.0, 0.4);
    for (float& value : taps) value = static_cast<float>(dist(rng));

    check(drafter_append_context_cpu(dweights, cpu_cache, taps, 0, error),
          "cpu append context: " + error);
    check(drafter_append_context(*drafter, *cache, taps, error),
          "gpu append context: " + error);
    check(drafter_cache_length(*cache) == cpu_cache.length,
          "gpu append advances the cache length");

    // The second append must continue at the cache length on both paths.
    std::vector<float> taps2(static_cast<size_t>(4 * dcfg.feature_width()));
    for (float& value : taps2) value = static_cast<float>(dist(rng));
    check(drafter_append_context_cpu(dweights, cpu_cache, taps2, cpu_cache.length, error),
          "cpu append context (2): " + error);
    check(drafter_append_context(*drafter, *cache, taps2, error),
          "gpu append context (2): " + error);
    check(drafter_cache_length(*cache) == cpu_cache.length,
          "gpu append keeps the lengths in step");

    const int64_t n = dcfg.block_size - 1;
    const int32_t anchor = 3;
    std::vector<int32_t> want(static_cast<size_t>(n), -1);
    std::vector<int32_t> got(static_cast<size_t>(n), -1);
    std::vector<float> hidden_want(static_cast<size_t>(n * dcfg.hidden));
    std::vector<float> hidden_got(static_cast<size_t>(n * dcfg.hidden));
    check(drafter_propose_cpu(dweights, cpu_cache, target, anchor, n, want, hidden_want, error),
          "cpu propose: " + error);
    check(drafter_propose(*drafter, *cache, model_embedding(*model), model_lm_head(*model), anchor,
                          n, got, error, hidden_got),
          "gpu propose: " + error);

    float worst = 0.0f;
    float scale = 0.0f;
    for (size_t i = 0; i < hidden_want.size(); ++i) {
        worst = std::max(worst, std::fabs(hidden_want[i] - hidden_got[i]));
        scale = std::max(scale, std::fabs(hidden_want[i]));
    }
    std::printf("drafter propose hidden max|diff|=%.3g (scale %.3g)\n", static_cast<double>(worst),
                static_cast<double>(scale));
    check(worst <= 2e-3f * std::max(1.0f, scale), "drafter trunk matches the CPU reference");

    bool same = true;
    for (int64_t i = 0; i < n; ++i) {
        same = same && want[static_cast<size_t>(i)] == got[static_cast<size_t>(i)];
    }
    check(same, "drafter selector picks the same candidates");

    // Proposing must not disturb the context cache.
    check(drafter_cache_length(*cache) == cpu_cache.length,
          "propose leaves the drafter cache length untouched");
    std::vector<int32_t> again(static_cast<size_t>(n), -1);
    check(drafter_propose(*drafter, *cache, model_embedding(*model), model_lm_head(*model), anchor,
                          n, again, error),
          "gpu propose (repeat): " + error);
    bool repeat = true;
    for (int64_t i = 0; i < n; ++i) {
        repeat = repeat && again[static_cast<size_t>(i)] == got[static_cast<size_t>(i)];
    }
    check(repeat, "a repeated proposal is deterministic");

    // Truncate rewinds to the committed prefix and the proposal follows it.
    drafter_cache_truncate(*cache, rows);
    drafter_truncate_cpu(cpu_cache, rows);
    check(drafter_cache_length(*cache) == rows, "truncate rewinds the drafter cache");
    std::vector<int32_t> after_want(static_cast<size_t>(n), -1);
    std::vector<int32_t> after_got(static_cast<size_t>(n), -1);
    check(drafter_propose_cpu(dweights, cpu_cache, target, anchor, n, after_want, hidden_want,
                              error),
          "cpu propose after truncate: " + error);
    check(drafter_propose(*drafter, *cache, model_embedding(*model), model_lm_head(*model), anchor,
                          n, after_got, error, hidden_got),
          "gpu propose after truncate: " + error);
    worst = 0.0f;
    scale = 0.0f;
    for (size_t i = 0; i < hidden_want.size(); ++i) {
        worst = std::max(worst, std::fabs(hidden_want[i] - hidden_got[i]));
        scale = std::max(scale, std::fabs(hidden_want[i]));
    }
    std::printf("drafter truncated hidden max|diff|=%.3g (scale %.3g)\n",
                static_cast<double>(worst), static_cast<double>(scale));
    check(worst <= 2e-3f * std::max(1.0f, scale), "truncated context matches the CPU reference");

    // A full tile and a nonempty tail must append the same history as
    // independent rows, including the absolute positions of their keys.
    constexpr int64_t tile_rows = 37;
    std::vector<float> sequence(static_cast<size_t>(tile_rows * dcfg.feature_width()));
    for (float& value : sequence) value = static_cast<float>(dist(rng));
    drafter_cache_truncate(*cache, 0);
    check(drafter_append_context(*drafter, *cache, sequence, error),
          "tiled drafter append: " + error);
    check(drafter_propose(*drafter, *cache, model_embedding(*model), model_lm_head(*model),
                          anchor, n, got, error, hidden_got),
          "tiled drafter proposal: " + error);
    drafter_cache_truncate(*cache, 0);
    for (int64_t p = 0; p < tile_rows; ++p) {
        const size_t width = static_cast<size_t>(dcfg.feature_width());
        const std::span<const float> row(sequence.data() + p * width, width);
        check(drafter_append_context(*drafter, *cache, row, error),
              "single-row drafter append: " + error);
    }
    check(drafter_propose(*drafter, *cache, model_embedding(*model), model_lm_head(*model),
                          anchor, n, again, error, hidden_want),
          "single-row drafter proposal: " + error);
    check(again == got && std::memcmp(hidden_want.data(), hidden_got.data(),
                                      hidden_got.size() * sizeof(float)) == 0,
          "tiled history preserves proposal IDs and all hidden bits");

    // Nonuniform history, several turns of the ring, a repeated proposal
    // and changing block widths. Compare against a full linear KV cache.
    DrafterCache* local = create_drafter_cache(dcfg, capacity, error, true);
    check(local != nullptr, "sliding drafter cache: " + error);
    if (local) {
        const size_t feature = static_cast<size_t>(dcfg.feature_width());
        const int64_t slots = dcfg.sliding_window - 1 + dcfg.block_size;
        check(drafter_cache_bytes(*local) ==
                  static_cast<size_t>(slots * dcfg.layers * dcfg.kv_width()) * 4,
              "drafter KV bounded by the live window and block");
        drafter_cache_truncate(*local, 0);
        check(drafter_append_context(*drafter, *local, sequence, error) &&
                  drafter_propose(*drafter, *local, model_embedding(*model), model_lm_head(*model),
                                   anchor, n, got, error, hidden_got),
              "one prompt chunk longer than the ring: " + error);
        check(again == got && std::memcmp(hidden_want.data(), hidden_got.data(),
                                           hidden_got.size() * sizeof(float)) == 0,
              "long chunk writes each slot just once");
        check(drafter_begin_prompt(*local, 1) < 0, "cannot start on a live cache");
        for (int64_t visible : {3, 8, 9, 16, 22, 34, 37}) {
            drafter_cache_truncate(*cache, 0);
            drafter_cache_truncate(*local, 0);
            const int64_t first = drafter_begin_prompt(*local, visible);
            check(first == std::max<int64_t>(0, visible - dcfg.sliding_window + 1),
                  "first live drafter key");
            std::vector<int32_t> rejected(static_cast<size_t>(dcfg.block_size));
            check(!drafter_propose(*drafter, *local, model_embedding(*model), model_lm_head(*model),
                                    anchor, 1, rejected, error),
                  "incomplete prompt must not propose");
            error.clear();
            const auto context = std::span<const float>(sequence).first(visible * feature);
            check(drafter_append_context(*drafter, *cache, context, error) &&
                      drafter_append_context(*drafter, *local, context.subspan(first * feature), error),
                  "append sliding prompt: " + error);
            for (int64_t width : {3, 1, 2, 3, 3, 1}) {
                std::vector<int32_t> a(static_cast<size_t>(width)), b(a.size());
                std::vector<float> ah(static_cast<size_t>(width * dcfg.hidden)), bh(ah.size());
                check(drafter_propose(*drafter, *cache, model_embedding(*model), model_lm_head(*model),
                                       anchor, width, a, error, ah) &&
                          drafter_propose(*drafter, *local, model_embedding(*model), model_lm_head(*model),
                                           anchor, width, b, error, bh),
                      "compare sliding proposals: " + error);
                check(a == b && std::memcmp(ah.data(), bh.data(), ah.size() * sizeof(float)) == 0,
                      "sliding and linear proposals and hidden rows match exactly");
                std::fill(bh.begin(), bh.end(), -77.0f);
                check(drafter_propose(*drafter, *local, model_embedding(*model), model_lm_head(*model),
                                       anchor, width, b, error, bh) &&
                          a == b && std::memcmp(ah.data(), bh.data(), ah.size() * sizeof(float)) == 0,
                      "retry retains every committed key");
                const auto next = std::span<const float>(sequence).first((width + 1) * feature);
                check(drafter_append_context(*drafter, *cache, next, error) &&
                          drafter_append_context(*drafter, *local, next, error) &&
                          drafter_cache_length(*cache) == drafter_cache_length(*local),
                      "append after sliding proposal: " + error);
            }
        }
        destroy_drafter_cache(local);
    }

    // Only the last window is visible. The CPU can skip the masked
    // prefix while keeping exactly the same absolute RoPE positions.
    drafter_cache_truncate(*cache, 0);
    constexpr int64_t chunk = 256;
    std::vector<float> zeros(static_cast<size_t>(chunk * dcfg.feature_width()));
    for (int64_t p = 0; p < prefix; p += chunk) {
        if (!drafter_append_context(*drafter, *cache, zeros, error)) {
            check(false, "long drafter context: " + error);
            break;
        }
    }
    cpu_cache.length = prefix;
    check(drafter_append_context_cpu(dweights, cpu_cache, taps, prefix, error),
          "long CPU drafter suffix: " + error);
    check(drafter_append_context(*drafter, *cache, taps, error),
          "long GPU drafter suffix: " + error);
    check(drafter_cache_length(*cache) == prefix + rows, "long drafter length");
    check(drafter_propose_cpu(dweights, cpu_cache, target, anchor, n, want, hidden_want, error),
          "long CPU drafter proposal: " + error);
    check(drafter_propose(*drafter, *cache, model_embedding(*model), model_lm_head(*model),
                          anchor, n, got, error, hidden_got),
          "long GPU drafter proposal: " + error);
    check(got == want, "long context proposal IDs match the CPU reference");
    std::vector<float> repeated(hidden_got.size());
    check(drafter_propose(*drafter, *cache, model_embedding(*model), model_lm_head(*model),
                          anchor, n, again, error, repeated),
          "long GPU drafter repeat: " + error);
    check(again == got && std::memcmp(repeated.data(), hidden_got.data(),
                                      hidden_got.size() * sizeof(float)) == 0,
          "long context proposals and hidden rows repeat bitwise");

    destroy_drafter_cache(cache);
    destroy_drafter(drafter);
    destroy_model(model);
}

// ---------------------------------------------------------------------------
// Strict-lossless speculative decode on the device (verify + rollback)
// ---------------------------------------------------------------------------
class ScriptedDrafter final : public SpecDrafter {
public:
    ScriptedDrafter(int64_t block_size, int64_t prompt_count, std::vector<int32_t> continuation,
                    bool agree)
        : block_size_(block_size),
          prompt_count_(prompt_count),
          continuation_(std::move(continuation)),
          agree_(agree) {}

    int64_t block_size() const override { return block_size_; }

    bool append(std::span<const float> taps, int64_t first, std::string& error) override {
        (void)taps;
        (void)first;
        error.clear();
        return true;
    }

    bool propose(int32_t anchor, int64_t position, int64_t n, std::span<int32_t> out,
                 std::string& error) override {
        (void)anchor;
        error.clear();
        for (int64_t i = 0; i < n; ++i) {
            const int64_t at = position + 1 + i - prompt_count_;
            int32_t token = 0;
            if (at >= 0 && at < static_cast<int64_t>(continuation_.size())) {
                token = continuation_[static_cast<size_t>(at)];
            }
            out[static_cast<size_t>(i)] = agree_ ? token : token + 1;
        }
        return true;
    }

    void truncate(int64_t length) override { (void)length; }

private:
    int64_t block_size_;
    int64_t prompt_count_;
    std::vector<int32_t> continuation_;
    bool agree_;
};

std::vector<int32_t> plain_greedy(Model& model, Cache& cache, int64_t vocab,
                                  std::span<const int32_t> prompt, int64_t max_new) {
    std::vector<float> logits(static_cast<size_t>(prompt.size() * vocab));
    std::vector<int32_t> out;
    std::string error;
    if (!forward(model, cache, prompt, 0, 0, logits, error)) {
        std::printf("FAIL plain greedy prefill: %s\n", error.c_str());
        return out;
    }
    int32_t next = 0;
    {
        float best = logits[(prompt.size() - 1) * vocab];
        for (int64_t i = 0; i < vocab; ++i) {
            if (logits[(prompt.size() - 1) * vocab + i] > best) {
                best = logits[(prompt.size() - 1) * vocab + i];
                next = static_cast<int32_t>(i);
            }
        }
    }
    int64_t position = static_cast<int64_t>(prompt.size());
    std::vector<float> step(static_cast<size_t>(vocab));
    for (int64_t i = 0; i < max_new; ++i) {
        out.push_back(next);
        if (!forward(model, cache, std::span<const int32_t>(&next, 1), position, 1, step, error)) {
            std::printf("FAIL plain greedy step: %s\n", error.c_str());
            break;
        }
        ++position;
        next = 0;
        float best = step[0];
        for (int64_t t = 1; t < vocab; ++t) {
            if (step[static_cast<size_t>(t)] > best) {
                best = step[static_cast<size_t>(t)];
                next = static_cast<int32_t>(t);
            }
        }
    }
    return out;
}

void test_speculative_lossless() {
    const GlimmerConfig cfg = synthetic_glimmer_config();
    const std::vector<int32_t> prompt{5, 7, 9};
    const int64_t max_new = 8;
    const std::vector<int64_t> taps{1, 2, 3};
    std::string error;

    GraphPair reference;
    if (!make_graph(cfg, 64, 0x1234, reference)) return;
    const std::vector<int32_t> plain =
        plain_greedy(*reference.model, *reference.cache, cfg.vocab, prompt, max_new + 16);
    check(static_cast<int64_t>(plain.size()) >= max_new, "plain greedy produced enough tokens");

    for (int64_t width : {0, 1, 3, 7}) {
        for (bool agree : {true, false}) {
            GraphPair pair;
            if (!make_graph(cfg, 64, 0x1234, pair)) return;
            // Exercise a partial final prefill chunk and verify wider than that chunk.
            const int64_t chunk = agree ? 2 : 0;
            GpuSpecTarget target(*pair.model, *pair.cache, cfg, taps, chunk);
            check(target.prefill_rows() == (agree ? 2 : cfg.slack_rows),
                  "speculative prefill respects the requested chunk");
            ScriptedDrafter drafter(16, static_cast<int64_t>(prompt.size()), plain, agree);
            SpeculativeResult result;
            const bool ok = speculative_greedy(target, drafter, prompt, max_new, width,
                                               std::span<const int32_t>(), result, error);
            check(ok, "speculative run: " + error);
            if (!ok) {
                destroy_cache(pair.cache);
                destroy_model(pair.model);
                continue;
            }
            std::vector<int32_t> expected(plain.begin(), plain.begin() + max_new);
            const bool same = result.tokens == expected;
            if (!same) {
                std::printf("width %lld agree %d:",
                            static_cast<long long>(width), agree ? 1 : 0);
                for (int32_t token : result.tokens) std::printf(" %d", token);
                std::printf("\n  expected:");
                for (int32_t token : expected) std::printf(" %d", token);
                std::printf("\n");
            }
            const std::string label = "width " + std::to_string(width) + (agree ? " agree" : " reject");
            check(same, label + " reproduces the plain greedy sequence");
            if (width > 0) check(result.stats.drafted > 0, label + " drafts tokens");
            if (agree && width > 0) {
                check(result.stats.accepted > 0, label + " accepts drafts");
                check(result.stats.target_forwards < max_new,
                      label + " needs fewer target forwards than plain decoding");
            }
            if (!agree) check(result.stats.accepted == 0, label + " accepts nothing");
            destroy_cache(pair.cache);
            destroy_model(pair.model);
        }
    }
    destroy_cache(reference.cache);
    destroy_model(reference.model);
}

void checked_hip(hipError_t rc) {
    if (rc != hipSuccess) throw std::runtime_error(hipGetErrorString(rc));
}

template <typename T>
struct TestBuffer {
    T* p = nullptr;
    size_t n;
    explicit TestBuffer(size_t count) : n(count) {
        checked_hip(hipMalloc(&p, n * sizeof(T)));
    }
    ~TestBuffer() { check(hipFree(p) == hipSuccess, "free test buffer"); }
    TestBuffer(const TestBuffer&) = delete;
    TestBuffer& operator=(const TestBuffer&) = delete;
    void put(const std::vector<T>& src) {
        if (src.size() != n) throw std::runtime_error("unexpected test buffer size");
        checked_hip(hipMemcpy(p, src.data(), n * sizeof(T), hipMemcpyHostToDevice));
    }
    std::vector<T> get() const {
        std::vector<T> out(n);
        checked_hip(hipMemcpy(out.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
        return out;
    }
};

void equal_floats(const std::vector<float>& a, const std::vector<float>& b,
                  const char* label) {
    check(a.size() == b.size() &&
              std::all_of(a.begin(), a.end(), [](float x) { return std::isfinite(x); }) &&
              std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0,
          label);
}

void test_pclq_epilogues() try {
    std::mt19937 rng(20270105);
    auto input = [&](size_t n) {
        std::vector<float> values(n);
        for (float& x : values) x = std::uniform_real_distribution<float>(-3, 3)(rng);
        std::fill_n(values.begin(), 128, 0.0f);
        return values;
    };

    // A host addition separates two ordinary normalizations. Both scales
    // must see exactly the same squared terms and reduction tree.
    constexpr int hidden = 6656;
    constexpr float eps = 1.e-6f;
    for (int rows : {1, 4, 17}) {
        const int n = hidden * rows;
        TestBuffer<float> x(n), add(hidden), norm(hidden), tmp(n), ref(n), residual(n), out(n);
        x.put(input(n));
        add.put(input(hidden));
        norm.put(input(hidden));
        auto original = input(n);
        residual.put(original);
        rmsnorm(nullptr, x.p, add.p, rows, hidden, eps, 1.0f, tmp.p);
        auto expected = tmp.get();
        for (int i = 0; i < n; ++i) expected[i] += original[i];
        tmp.put(expected);
        rmsnorm(nullptr, tmp.p, norm.p, rows, hidden, 1.e-5f, 1.0f, ref.p);
        detail::pclq_residual(nullptr, rows, x.p, add.p, norm.p, residual.p, out.p, eps, 1.e-5f);
        checked_hip(hipGetLastError());
        equal_floats(expected, residual.get(), "PCLQ residual bits");
        equal_floats(ref.get(), out.get(), "PCLQ next input bits");
    }

    // Verify spans the ring boundary. Check the overwritten slots, all
    // untouched slots and the rollback image as well as the float heads.
    constexpr int rows = 4, ring = 19, dim = 128, nq = rows * 32 * dim, nk = rows * 2 * dim;
    constexpr int64_t start = 2 * ring - 2;
    constexpr float post = 1.5381f;
    TestBuffer<float> q(nq), k(nk), v(nk), rq(nq), rk(nk);
    TestBuffer<uint16_t> kc(2 * ring * dim), vc(kc.n), ks(nk), vs(nk);
    TestBuffer<int64_t> position(1);
    position.put({start});
    const auto q0 = input(nq), k0 = input(nk), v0 = input(nk);
    v.put(v0);
    std::vector<uint16_t> old_k(kc.n), old_v(vc.n);
    for (auto& h : old_k) h = rng();
    for (auto& h : old_v) h = rng();
    for (bool global : {false, true}) {
        for (bool kv_only : {false, true}) {
            q.put(q0);
            k.put(k0);
            kc.put(old_k);
            vc.put(old_v);
            if (!kv_only) rmsnorm(nullptr, q.p, nullptr, rows * 32, dim, eps, post, rq.p);
            rmsnorm(nullptr, k.p, nullptr, rows * 2, dim, eps, 1.0f, rk.p);
            if (!global) {
                if (!kv_only) apply_rope(nullptr, rq.p, rows, 32, dim, start, 500000);
                apply_rope(nullptr, rk.p, rows, 2, dim, start, 500000);
            }
            detail::pclq_qk(nullptr, rows, q.p, k.p, v.p, global, kv_only, eps, post, 500000.f,
                            0, position.p, ring, kc.p, vc.p, ks.p, vs.p);
            checked_hip(hipGetLastError());
            const auto expected = rk.get();
            equal_floats(kv_only ? q0 : rq.get(), q.get(), "PCLQ query bits");
            equal_floats(expected, k.get(), "PCLQ key bits");
            auto keys = old_k, values = old_v;
            if (!global) {
                std::vector<uint16_t> save_k(nk), save_v(nk);
                for (int r = 0; r < rows; ++r) {
                    for (int h = 0; h < 2; ++h) {
                        for (int j = 0; j < dim; ++j) {
                            const int i = (2 * r + h) * dim + j;
                            const int slot = (h * ring + (start + r) % ring) * dim + j;
                            const int saved = (h * rows + r) * dim + j;
                            save_k[saved] = old_k[slot];
                            save_v[saved] = old_v[slot];
                            keys[slot] = f32_to_bf16_bits(expected[i]);
                            values[slot] = f32_to_bf16_bits(v0[i]);
                        }
                    }
                }
                check(save_k == ks.get() && save_v == vs.get(), "PCLQ saved SWA slots");
            }
            check(keys == kc.get() && values == vc.get(), "PCLQ complete SWA cache");
        }
    }
} catch (const std::exception& e) {
    check(false, std::string("PCLQ epilogues: ") + e.what());
}

void test_packed_head() try {
    constexpr int rows = 32, cols = 6656;
    constexpr int words = 96 * (cols / 256);
    std::mt19937 rng(645241);
    TestBuffer<uint16_t> raw(rows * cols);
    TestBuffer<float> x(16 * cols), tmp(16 * cols), y(rows * 16);
    std::vector<float> input(x.n);
    for (auto& f : input) f = std::uniform_real_distribution<float>(-3, 3)(rng);
    x.put(input);
    std::vector<uint16_t> weights(raw.n);
    for (auto& v : weights) v = (rng() & 0x807f) | ((111 + rng() % 15) << 7);
    constexpr uint16_t rare[] = {0, 0x8000, 1, 0x8001, 0x3f00, 0x4000, 0xc091, 0x3515};
    for (int r = 0; r < rows; ++r) {
        // A full side table in both one tile and many tiles.
        for (int i = 0; i < (r == 0 ? 0 : 30); ++i) {
            int col = r == 1 ? i : (cols - 1 - 211 * i);
            weights[r * cols + col] = rare[(r + i) % 8];
        }
    }
    raw.put(weights);
    uint32_t* packed = nullptr;
    size_t bytes = 0;
    std::string error;
    bool ok = detail::pack_bf16_head(raw.p, rows, cols, packed, bytes, error);
    check(ok && packed && bytes == rows * (4 * words + 64), "pack BF16 head: " + error);
    if (!packed) return;
    std::unique_ptr<uint32_t, decltype(&hipFree)> guard(packed, hipFree);
    std::vector<uint32_t> data(bytes / sizeof(uint32_t));
    checked_hip(hipMemcpy(data.data(), packed, bytes, hipMemcpyDeviceToHost));
    const auto exact = [&] {
        for (int r = 0; r < rows; ++r) {
            const uint32_t* side = data.data() + rows * words + r * 16;
            for (int col = 0; col < cols; ++col) {
                const int tile = col / 256, lane = col % 32, j = (col / 32) % 8;
                const uint32_t* base = data.data() + r * words + tile * 96;
                const unsigned byte = (base[2 * lane + j / 4] >> (8 * (j % 4))) & 255;
                const unsigned code = (base[64 + lane] >> (4 * j)) & 15;
                uint16_t v;
                if (code == 15) {
                    if (byte >= 30 || !(side[15] & (1u << tile))) return false;
                    v = static_cast<uint16_t>(side[byte / 2] >> (16 * (byte % 2)));
                } else {
                    v = ((111 + code) << 7) | ((byte & 128) << 8) | (byte & 127);
                }
                if (v != weights[r * cols + col]) return false;
            }
        }
        return true;
    };
    check(exact(), "recover every original BF16 bit");
    data[0] ^= 1;
    check(!exact(), "detect a changed BF16 mantissa");
    MatrixView ref{rows, cols, nullptr, nullptr, nullptr, raw.p};
    MatrixView head{rows, cols, nullptr, nullptr, nullptr, nullptr, packed};
    for (int i = 0; i < 16; ++i)
        bf16_head(nullptr, ref, x.p + i * cols, 1, y.p + i * rows);
    const auto expected = y.get();
    for (int n : {1, 2, 3, 4, 5, 7, 8, 15, 16}) {
        for (bool scratch : {false, true}) {
            checked_hip(hipMemset(y.p, 0xff, y.n * sizeof(float)));
            bf16_head(nullptr, head, x.p, n, y.p, scratch ? tmp.p : nullptr);
            checked_hip(hipGetLastError());
            const auto result = y.get();
            check(std::memcmp(result.data(), expected.data(), n * rows * sizeof(float)) == 0,
                  "packed head bit parity " + std::to_string(n));
        }
    }
    weights[cols + 30] = 0;
    raw.put(weights);
    ok = detail::pack_bf16_head(raw.p, rows, cols, packed, bytes, error);
    check(ok && !packed && !bytes, "31 exceptions must keep the original head");
    if (packed) checked_hip(hipFree(packed));
} catch (const std::exception& e) {
    check(false, std::string("packed head: ") + e.what());
}

void test_bf16_boundaries() {
    constexpr int cols = 6656, rows = 8;
    std::vector<uint16_t> bits(rows * cols);
    for (int i = 0; i < rows * cols; ++i)
        bits[i] = (i / cols) % 2 ? 0xbf00 : 0x4000; // -0.5 or 2
    const int32_t tokens[] = {3, 6};
    uint16_t* weights = nullptr;
    int32_t* ids = nullptr;
    float *x = nullptr, *y = nullptr;
    float result[16 * rows]{};
    const size_t bytes = bits.size() * sizeof(uint16_t);
    if (hipMalloc(&weights, bytes) == hipSuccess && hipMalloc(&ids, sizeof(tokens)) == hipSuccess &&
        hipMalloc(&x, 16 * cols * sizeof(float)) == hipSuccess &&
        hipMalloc(&y, sizeof(result)) == hipSuccess &&
        hipMemcpy(weights, bits.data(), bytes, hipMemcpyHostToDevice) == hipSuccess &&
        hipMemcpy(ids, tokens, sizeof(tokens), hipMemcpyHostToDevice) == hipSuccess) {
        MatrixView view{rows, cols, nullptr, nullptr, nullptr, weights};
        embedding_lookup(nullptr, view, ids, 2, x);
        bf16_head(nullptr, view, x, 2, y);
        check(hipMemcpy(result, y, 2 * rows * sizeof(float), hipMemcpyDeviceToHost) == hipSuccess,
              "BF16 boundary download");
        for (int i = 0; i < 2 * rows; ++i)
            check(result[i] == cols * (i < rows ? -0.5f : 2.f) * (i % 2 ? -0.5f : 2.f),
                  "BF16 embedding and head exact dot product");

        // Nonuniform signed values make reassociation and row swaps observable.
        std::mt19937 rng(20270101);
        for (auto& w : bits) w = (rng() & 0x807f) | ((121 + rng() % 12) << 7);
        std::vector<float> input(16 * cols);
        for (auto& value : input) value = std::uniform_real_distribution<float>(-2, 2)(rng);
        float reference[16 * rows]{};
        check(hipMemcpy(weights, bits.data(), bytes, hipMemcpyHostToDevice) == hipSuccess &&
                  hipMemcpy(x, input.data(), input.size() * sizeof(float),
                            hipMemcpyHostToDevice) == hipSuccess,
              "BF16 verify inputs");
        for (int t = 0; t < 16; ++t)
            bf16_head(nullptr, view, x + t * cols, 1, y + t * rows);
        check(hipMemcpy(reference, y, sizeof(reference), hipMemcpyDeviceToHost) == hipSuccess,
              "BF16 single-row reference");
        for (int count : {2, 3, 4, 7, 8, 15, 16}) {
            check(hipMemset(y, 0, sizeof(result)) == hipSuccess, "clear BF16 output");
            bf16_head(nullptr, view, x, count, y);
            check(hipMemcpy(result, y, sizeof(result), hipMemcpyDeviceToHost) == hipSuccess &&
                      std::memcmp(result, reference, count * rows * sizeof(float)) == 0,
                  "BF16 drafter/verify head bit parity");
        }
    } else {
        check(false, "BF16 boundary setup");
    }
    (void)hipFree(weights);
    (void)hipFree(ids);
    (void)hipFree(x);
    (void)hipFree(y);
}

} // namespace

void test_gpu_feedback();

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    // Explicit dual-device lane. The normal smoke test uses device 0 only.
    if (argc == 2 && std::strcmp(argv[1], "--switch-devices") == 0) {
        int count = 0;
        if (hipGetDeviceCount(&count) != hipSuccess || count < 2) {
            std::fprintf(stderr, "device switching requires two visible GPUs\n");
            return 1;
        }
        for (int device : {0, 1, 0}) {
            if (hipSetDevice(device) != hipSuccess) return 1;
            test_matmul(128, 6656, 128, true);
            if (g_failures) return 1;
        }
        return 0;
    }
    if (argc != 1) {
        std::fprintf(stderr, "usage: uka-glimmer-gpu-test [--switch-devices]\n");
        return 2;
    }
    hipDeviceProp_t properties{};
    if (hipGetDeviceProperties(&properties, 0) != hipSuccess) {
        std::printf("FAIL no HIP device\n");
        return 1;
    }
    std::printf("device: %s (%s), %.1f GiB\n", properties.name, properties.gcnArchName,
                static_cast<double>(properties.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));

    try {
        test_gpu_feedback();
    } catch (const std::exception& e) {
        check(false, std::string("GPU speculation state ") + e.what());
    }
    test_bf16_boundaries();
    test_packed_head();
    test_pclq_epilogues();
    test_activation_layout(1, 6656);
    test_activation_layout(5, 19968);
    test_activation_layout(1, 6656, true);
    test_activation_layout(5, 19968, true);
    test_matmul(4096, 6656, 1);
    test_matmul(4096, 6656, 4);
    test_matmul(19968, 6656, 4);
    test_matmul(6656, 19968, 4);
    test_matmul(202048, 6656, 1);
    // Batched shapes across every matrix-core tiling: ragged token counts,
    // a full 16-token tile, and enough rows to need more than one N tile.
    test_matmul(19968, 6656, 15);
    test_matmul(4096, 6656, 16);
    test_matmul(6656, 19968, 17);
    test_matmul(19968, 6656, 129);
    // Full paired tiles with 16, 26 and 78 groups, including a second
    // token block. A 96-row matrix must stay on the unpaired path.
    test_matmul(128, 4096, 128, true);
    test_matmul(128, 6656, 256, true);
    test_matmul(128, 19968, 128, true);
    test_matmul(96, 6656, 512, true);
    test_matmul(96, 19968, 512, true);
    if (std::strncmp(properties.gcnArchName, "gfx1151", 7) == 0) {
        // Both Wave64 tile sizes, including a partial final workgroup.
        for (int tokens : {4, 8, 16, 33, 256}) test_matmul(96, 6656, tokens, true);
    }
    test_graph_parity();
    test_graph_incremental();
    test_graph_ring_wrap();
    test_verify_and_rollback();
    test_attention_long_context();
    test_drafter_parity();
    test_speculative_lossless();

    if (g_failures != 0) {
        std::printf("%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("glimmer GPU kernels: all checks passed\n");
    return 0;
}
