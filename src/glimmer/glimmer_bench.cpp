// Synthetic benchmark for the Muse Glimmer 1.5 30B INT4 path (P3).
//
// Measures, on the current HIP device and with synthetic tensors only:
//   * W4A8 GEMV (B=1) and batched GEMM at the canonical shapes
//     4096x6656 (q/o/gate), 19968x6656 (gate/up), 6656x19968 (down) and
//     202048x6656 (lm_head),
//   * the activation quantizer,
//   * hybrid KV attention (gs32 INT4 global layers and BF16 ring sliding-window
//     layers) plus the KV store kernels,
//   * one real-shape decoder layer end to end, and the resulting 52-layer
//     decode / prefill estimates,
//   * one real-shape DFlash-2 draft round (the drafter itself is measured end to
//     end; the verify side is composed from the measured per-layer and
//     per-attention numbers above).
//
// No checkpoint is read and no number here is extrapolated from a different
// machine: every latency below is measured on the device printed at startup.

#include "uka/glimmer_drafter_gpu.hpp"
#include "uka/glimmer_fractional_q4.hpp"
#include "uka/glimmer_gpu.hpp"
#include "uka/glimmer_graph.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace uka::glimmer;
using namespace uka::glimmer::gpu;

double now_seconds() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

std::vector<float> make_data(size_t count, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::vector<float> out(count);
    for (auto& value : out) value = static_cast<float>(normal(rng));
    return out;
}

struct HostMatrix {
    std::vector<uint8_t> packed;
    std::vector<uint16_t> scale;
    std::vector<uint16_t> offset;
    FractionalMatrix view;
};

HostMatrix make_matrix(int64_t rows, int64_t cols, uint64_t seed) {
    HostMatrix out;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> weight_scale(0.002, 0.02);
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

struct Activation {
    int8_t* codes = nullptr;
    int8_t* hi = nullptr;
    int8_t* lo = nullptr;
    int32_t* sums = nullptr;
    uint16_t* scale = nullptr;
    float* x = nullptr;
    float* out = nullptr;
};

bool make_activation(int64_t tokens, int64_t cols, int64_t rows, Activation& act,
                     std::string& error) {
    act.codes = static_cast<int8_t*>(alloc_device(static_cast<size_t>(tokens * cols), error, "codes"));
    act.sums = static_cast<int32_t*>(
        alloc_device(static_cast<size_t>(tokens * (cols / 256) * sizeof(int32_t)), error, "sums"));
    act.hi = static_cast<int8_t*>(
        alloc_device(static_cast<size_t>(tokens * (cols / 2)), error, "hi"));
    act.lo = static_cast<int8_t*>(
        alloc_device(static_cast<size_t>(tokens * (cols / 2)), error, "lo"));
    act.scale = static_cast<uint16_t*>(alloc_device(static_cast<size_t>(tokens * 2), error, "scale"));
    act.x = static_cast<float*>(alloc_device(static_cast<size_t>(tokens * cols) * sizeof(float), error, "x"));
    act.out = static_cast<float*>(alloc_device(static_cast<size_t>(tokens * rows) * sizeof(float),
                                               error, "out"));
    return act.codes && act.hi && act.lo && act.sums && act.scale && act.x && act.out;
}

void free_activation(Activation& act) {
    free_device(act.codes);
    free_device(act.hi);
    free_device(act.lo);
    free_device(act.sums);
    free_device(act.scale);
    free_device(act.x);
    free_device(act.out);
    act = Activation{};
}

struct Timing {
    double seconds = 0.0;
    int64_t iterations = 0;
};

template <typename Fn>
Timing measure(Fn&& fn, double target_seconds = 0.05, int64_t min_iterations = 5) {
    fn(); // warmup
    synchronize();
    Timing timing;
    const double start = now_seconds();
    do {
        fn();
        ++timing.iterations;
        synchronize();
        timing.seconds = now_seconds() - start;
    } while (timing.seconds < target_seconds || timing.iterations < min_iterations);
    return timing;
}

void print_row(const char* shape, int64_t rows, int64_t cols, int64_t tokens, double ms,
               double gb_per_s, double tops) {
    std::printf("%-14s %6lldx%-6lld B=%-3lld %9.3f ms %9.1f GB/s %7.2f TOPS\n", shape,
                static_cast<long long>(rows), static_cast<long long>(cols),
                static_cast<long long>(tokens), ms, gb_per_s, tops);
}

} // namespace

int main(int argc, char** argv) {
    const bool json = argc > 1 && std::string(argv[1]) == "--json";
    hipDeviceProp_t properties{};
    if (hipGetDeviceProperties(&properties, 0) != hipSuccess) {
        std::printf("error: no HIP device\n");
        return 1;
    }
    const double total_gib = static_cast<double>(properties.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0);
    std::printf("device: %s (%s), %.1f GiB, %d CUs\n", properties.name, properties.gcnArchName,
                total_gib, properties.multiProcessorCount);

    std::string error;
    struct Shape {
        const char* name;
        int64_t rows;
        int64_t cols;
    };
    const Shape shapes[] = {
        {"q/o/gate", 4096, 6656},
        {"ffn gate/up", 19968, 6656},
        {"ffn down", 6656, 19968},
        {"lm_head", 202048, 6656},
    };
    const int64_t token_batches[] = {1, 4, 16, 64, 128, 256};

    std::printf("\n== W4A8 matmul (synthetic packed fractional_q4 weights) ==\n");
    for (const Shape& shape : shapes) {
        HostMatrix host = make_matrix(shape.rows, shape.cols, 1000 + shape.rows);
        UploadedMatrix device;
        const double upload_start = now_seconds();
        if (!upload_matrix(device, host.view, error)) {
            std::printf("error: %s\n", error.c_str());
            return 1;
        }
        const double upload_seconds = now_seconds() - upload_start;
        const size_t weight_bytes = host.packed.size() + host.scale.size() * 2 + host.offset.size() * 2;
        std::printf("%s: %.1f MiB weights, upload %.1f ms\n", shape.name,
                    static_cast<double>(weight_bytes) / (1024.0 * 1024.0), upload_seconds * 1e3);

        for (int64_t tokens : token_batches) {
            if (shape.rows >= 200000 && tokens > 16) continue; // keep the run short
            if (tokens > 64 && shape.rows < 19968) continue;   // small shapes: skip the long rows
            Activation act;
            if (!make_activation(tokens, shape.cols, shape.rows, act, error)) {
                std::printf("error: %s\n", error.c_str());
                return 1;
            }
            const std::vector<float> x = make_data(static_cast<size_t>(tokens * shape.cols), 77 + tokens);
            if (!copy_to_device(act.x, x.data(), x.size() * sizeof(float), error, "upload x")) {
                std::printf("error: %s\n", error.c_str());
                return 1;
            }
            const ActivationView view{act.codes, act.sums, act.scale, act.hi, act.lo};
            const Timing quant = measure([&] {
                quantize_activations(nullptr, act.x, tokens, shape.cols, view);
            });
            const Timing matmul = measure([&] {
                w4a8_matmul(nullptr, device.view, view, tokens, act.out);
            });
            const double ms = matmul.seconds * 1e3 / static_cast<double>(matmul.iterations);
            const double moved = static_cast<double>(weight_bytes) +
                                 static_cast<double>(tokens * shape.cols) * 1.0 +
                                 static_cast<double>(tokens * shape.rows) * 4.0;
            const double gb_per_s = moved / (ms * 1e6);
            const double ops = 2.0 * static_cast<double>(tokens) * static_cast<double>(shape.rows) *
                               static_cast<double>(shape.cols);
            const double tops = ops / (ms * 1e9);
            print_row(shape.name, shape.rows, shape.cols, tokens, ms, gb_per_s, tops);
            std::printf("    quantize: %.3f ms (%lld iters)\n",
                        quant.seconds * 1e3 / static_cast<double>(quant.iterations),
                        static_cast<long long>(quant.iterations));
            if (json) {
                std::printf("DATA matmul,%s,%lld,%lld,%lld,%.6f,%.3f,%.4f\n", shape.name,
                            static_cast<long long>(shape.rows), static_cast<long long>(shape.cols),
                            static_cast<long long>(tokens), ms, gb_per_s, tops);
            }
            free_activation(act);
        }
        free_matrix(device);
    }

    // -----------------------------------------------------------------------
    // Hybrid KV attention
    // -----------------------------------------------------------------------
    std::printf("\n== hybrid KV attention ==\n");
    GlimmerConfig cfg; // canonical 30B text config
    const int64_t capacity = 4096;
    for (int which = 0; which < 2; ++which) {
        GlimmerConfig attn_cfg = cfg;
        attn_cfg.layers = 1;
        attn_cfg.global_layer_period = which == 0 ? 1 : 4; // layer 0 global / sliding
        const bool global = attn_cfg.global_layer(0);
        Cache* cache = create_cache(attn_cfg, capacity, error);
        if (cache == nullptr) {
            std::printf("error: %s\n", error.c_str());
            return 1;
        }
        const int64_t context = global ? capacity : attn_cfg.sliding_window;
        const std::vector<float> k = make_data(static_cast<size_t>(context * attn_cfg.kv_width()), 31);
        const std::vector<float> v = make_data(static_cast<size_t>(context * attn_cfg.kv_width()), 32);
        float* k_dev = static_cast<float*>(alloc_device(k.size() * sizeof(float), error, "k"));
        float* v_dev = static_cast<float*>(alloc_device(v.size() * sizeof(float), error, "v"));
        if (!copy_to_device(k_dev, k.data(), k.size() * sizeof(float), error, "upload k") ||
            !copy_to_device(v_dev, v.data(), v.size() * sizeof(float), error, "upload v")) {
            std::printf("error: %s\n", error.c_str());
            return 1;
        }
        kv_store(nullptr, *cache, 0, 0, context, k_dev, v_dev);
        synchronize();

        const Timing store = measure([&] { kv_store(nullptr, *cache, 0, 0, 1, k_dev, v_dev); });

        for (int64_t tokens : {1, 32}) {
            std::vector<float> q = make_data(static_cast<size_t>(tokens * attn_cfg.attn_width()), 33);
            float* q_dev = static_cast<float*>(alloc_device(q.size() * sizeof(float), error, "q"));
            float* out_dev = static_cast<float*>(alloc_device(q.size() * sizeof(float), error, "attn out"));
            if (!copy_to_device(q_dev, q.data(), q.size() * sizeof(float), error, "upload q")) {
                std::printf("error: %s\n", error.c_str());
                return 1;
            }
            const int64_t start = context - tokens;
            const Timing attn = measure([&] {
                attention(nullptr, *cache, 0, q_dev, start, tokens, out_dev);
            }, 0.05, 5);
            const double ms = attn.seconds * 1e3 / static_cast<double>(attn.iterations);
            const double kv_bytes = global
                                        ? static_cast<double>(attn_cfg.kv_heads * context *
                                                              (attn_cfg.head_dim / 2 + 4 * 2))
                                        : static_cast<double>(attn_cfg.kv_heads * context *
                                                              attn_cfg.head_dim * 2 * 2);
            std::printf("%-9s %-8s keys=%-5lld B=%-3lld %9.3f ms  kv %.1f MiB  %.1f GB/s(unique)\n",
                        global ? "global" : "sliding", global ? "gs32-int4" : "bf16-ring",
                        static_cast<long long>(context), static_cast<long long>(tokens), ms,
                        kv_bytes / (1024.0 * 1024.0), kv_bytes / (ms * 1e6));
            if (json) {
                std::printf("DATA attention,%s,%lld,%lld,%.6f,%.3f\n", global ? "global" : "sliding",
                            static_cast<long long>(context), static_cast<long long>(tokens), ms,
                            kv_bytes / (ms * 1e6));
            }
            free_device(q_dev);
            free_device(out_dev);
        }
        std::printf("kv_store 1 token (%s): %.4f ms\n", global ? "global" : "sliding",
                    store.seconds * 1e3 / static_cast<double>(store.iterations));
        if (json) {
            std::printf("DATA kv_store,%s,%.6f\n", global ? "global" : "sliding",
                        store.seconds * 1e3 / static_cast<double>(store.iterations));
        }
        free_device(k_dev);
        free_device(v_dev);
        destroy_cache(cache);
    }

    // -----------------------------------------------------------------------
    // One real-shape decoder layer, then the 52-layer estimate
    // -----------------------------------------------------------------------
    std::printf("\n== one real-shape decoder layer ==\n");
    GlimmerConfig layer_cfg;
    layer_cfg.layers = 1;
    layer_cfg.vocab = 256; // exclude lm_head from the per-layer measurement
    layer_cfg.global_layer_period = 4; // sliding-window layer 0
    GlimmerWeights layer_weights = make_synthetic_glimmer_weights(layer_cfg, 555);
    Model* layer_model = create_model(layer_weights, error);
    if (layer_model == nullptr) {
        std::printf("error: %s\n", error.c_str());
        return 1;
    }
    Cache* layer_cache = create_cache(layer_cfg, capacity, error);
    if (layer_cache == nullptr) {
        std::printf("error: %s\n", error.c_str());
        return 1;
    }
    std::printf("one layer holds %.1f MiB of weights (device total %.2f GiB)\n",
                static_cast<double>(model_bytes(*layer_model)) / (1024.0 * 1024.0),
                static_cast<double>(model_bytes(*layer_model)) / (1024.0 * 1024.0 * 1024.0));
    double layer_decode_ms = 0.0;
    double layer_prefill_ms = 0.0;
    // Verify blocks are 4/8/16 rows; 32 stays as the prefill reference.
    double layer_ms_by_rows[33] = {0.0};
    for (int64_t tokens : {1, 4, 8, 16, 32, 64, 128, 256}) {
        std::vector<int32_t> ids(static_cast<size_t>(tokens), 7);
        std::vector<float> logits(static_cast<size_t>(tokens) * layer_cfg.vocab, 0.0f);
        const Timing timing = measure([&] {
            if (!forward(*layer_model, *layer_cache, ids, 0, 0, logits, error)) {
                std::printf("error: %s\n", error.c_str());
            }
        }, 0.05, 5);
        const double ms = timing.seconds * 1e3 / static_cast<double>(timing.iterations);
        std::printf("layer forward B=%-3lld %.3f ms\n", static_cast<long long>(tokens), ms);
        layer_ms_by_rows[tokens] = ms;
        if (tokens == 1) layer_decode_ms = ms;
        else if (tokens == 32) layer_prefill_ms = ms;
        if (json) {
            std::printf("DATA layer,%lld,%.6f\n", static_cast<long long>(tokens), ms);
        }
    }
    destroy_cache(layer_cache);
    destroy_model(layer_model);

    // Attention cost at a realistic context, used to extend the layer estimate.
    double global_attn_decode_ms = 0.0;
    double sliding_attn_decode_ms = 0.0;
    double global_attn_prefill_ms = 0.0;
    double sliding_attn_prefill_ms = 0.0;
    double global_attn_ms_by_rows[33] = {0.0};
    double sliding_attn_ms_by_rows[33] = {0.0};
    for (int which = 0; which < 2; ++which) {
        GlimmerConfig attn_cfg = cfg;
        attn_cfg.layers = 1;
        attn_cfg.global_layer_period = which == 0 ? 1 : 4;
        Cache* cache = create_cache(attn_cfg, capacity, error);
        const int64_t context = attn_cfg.global_layer(0) ? capacity : attn_cfg.sliding_window;
        const std::vector<float> kv = make_data(static_cast<size_t>(context * attn_cfg.kv_width()), 41);
        float* kv_dev = static_cast<float*>(alloc_device(kv.size() * sizeof(float), error, "kv"));
        copy_to_device(kv_dev, kv.data(), kv.size() * sizeof(float), error, "upload kv");
        kv_store(nullptr, *cache, 0, 0, context, kv_dev, kv_dev);
        const int64_t prefill_tokens = 32;
        std::vector<float> q = make_data(
            static_cast<size_t>(prefill_tokens * attn_cfg.attn_width()), 42);
        float* q_dev = static_cast<float*>(alloc_device(q.size() * sizeof(float), error, "q"));
        float* out_dev = static_cast<float*>(alloc_device(q.size() * sizeof(float), error, "out"));
        copy_to_device(q_dev, q.data(), q.size() * sizeof(float), error, "upload q");
        const Timing one = measure([&] {
            attention(nullptr, *cache, 0, q_dev, context - 1, 1, out_dev);
        }, 0.05, 5);
        const double one_ms = one.seconds * 1e3 / static_cast<double>(one.iterations);
        const Timing many = measure([&] {
            attention(nullptr, *cache, 0, q_dev, context - prefill_tokens, prefill_tokens, out_dev);
        }, 0.05, 5);
        const double many_ms = many.seconds * 1e3 / static_cast<double>(many.iterations);
        for (int64_t rows : {4, 8, 16}) {
            const Timing block = measure([&] {
                attention(nullptr, *cache, 0, q_dev, context - rows, rows, out_dev);
            }, 0.05, 5);
            const double block_ms = block.seconds * 1e3 / static_cast<double>(block.iterations);
            if (attn_cfg.global_layer(0)) global_attn_ms_by_rows[rows] = block_ms;
            else sliding_attn_ms_by_rows[rows] = block_ms;
            std::printf("%-9s attention block M=%-2lld %.3f ms\n",
                        attn_cfg.global_layer(0) ? "global" : "sliding",
                        static_cast<long long>(rows), block_ms);
            if (json) {
                std::printf("DATA attention_block,%s,%lld,%.6f\n",
                            attn_cfg.global_layer(0) ? "global" : "sliding",
                            static_cast<long long>(rows), block_ms);
            }
        }
        std::printf("%-9s attention: decode %.3f ms, prefill(32) %.3f ms\n",
                    attn_cfg.global_layer(0) ? "global" : "sliding", one_ms, many_ms);
        if (attn_cfg.global_layer(0)) {
            global_attn_decode_ms = one_ms;
            global_attn_prefill_ms = many_ms;
        } else {
            sliding_attn_decode_ms = one_ms;
            sliding_attn_prefill_ms = many_ms;
        }
        free_device(kv_dev);
        free_device(q_dev);
        free_device(out_dev);
        destroy_cache(cache);
    }

    // lm_head cost at the real vocabulary size, measured separately.
    HostMatrix lm = make_matrix(cfg.vocab, cfg.hidden, 4242);
    UploadedMatrix lm_dev;
    if (!upload_matrix(lm_dev, lm.view, error)) {
        std::printf("error: %s\n", error.c_str());
        return 1;
    }
    Activation lm_act;
    make_activation(1, cfg.hidden, cfg.vocab, lm_act, error);
    const std::vector<float> lm_x = make_data(static_cast<size_t>(cfg.hidden), 43);
    copy_to_device(lm_act.x, lm_x.data(), lm_x.size() * sizeof(float), error, "upload lm x");
    const ActivationView lm_view{lm_act.codes, lm_act.sums, lm_act.scale, lm_act.hi, lm_act.lo};
    quantize_activations(nullptr, lm_act.x, 1, cfg.hidden, lm_view);
    const Timing lm_timing = measure([&] {
        w4a8_gemv(nullptr, lm_dev.view, lm_view, lm_act.out);
    }, 0.05, 5);
    const double lm_head_ms = lm_timing.seconds * 1e3 / static_cast<double>(lm_timing.iterations);
    std::printf("lm_head GEMV (202048x6656): %.3f ms\n", lm_head_ms);
    free_activation(lm_act);
    free_matrix(lm_dev);

    // lm_head cost for a verify block of M rows (the drafter's own head is the
    // same raw 202048x6656 matrix).
    double lm_head_ms_by_rows[33] = {0.0};
    HostMatrix lm_block = make_matrix(cfg.vocab, cfg.hidden, 4242);
    UploadedMatrix lm_block_dev;
    if (!upload_matrix(lm_block_dev, lm_block.view, error)) {
        std::printf("error: %s\n", error.c_str());
        return 1;
    }
    for (int64_t rows : {4, 8, 16}) {
        Activation block_act;
        if (!make_activation(rows, cfg.hidden, cfg.vocab, block_act, error)) {
            std::printf("error: %s\n", error.c_str());
            return 1;
        }
        const std::vector<float> block_x = make_data(static_cast<size_t>(rows * cfg.hidden), 43);
        copy_to_device(block_act.x, block_x.data(), block_x.size() * sizeof(float), error,
                       "upload lm block x");
        const ActivationView block_view{block_act.codes, block_act.sums, block_act.scale,
                                        block_act.hi, block_act.lo};
        quantize_activations(nullptr, block_act.x, rows, cfg.hidden, block_view);
        const Timing block_timing = measure([&] {
            w4a8_matmul(nullptr, lm_block_dev.view, block_view, rows, block_act.out);
        }, 0.05, 5);
        lm_head_ms_by_rows[rows] =
            block_timing.seconds * 1e3 / static_cast<double>(block_timing.iterations);
        std::printf("lm_head block M=%-2lld %.3f ms\n", static_cast<long long>(rows),
                    lm_head_ms_by_rows[rows]);
        free_activation(block_act);
    }
    free_matrix(lm_block_dev);

    const double decode_ms = cfg.layers * layer_decode_ms + 13.0 * global_attn_decode_ms +
                             39.0 * sliding_attn_decode_ms + lm_head_ms;
    const double prefill_ms = cfg.layers * layer_prefill_ms + 13.0 * global_attn_prefill_ms +
                              39.0 * sliding_attn_prefill_ms;
    std::printf("\n== 52-layer estimate (one measured layer x 52 + measured attention + lm_head) ==\n");
    std::printf("decode (1 token, 4096 global ctx / 2048 sliding ctx): %.2f ms  -> %.2f tok/s\n",
                decode_ms, 1000.0 / decode_ms);
    std::printf("prefill (32 tokens, same context):                    %.2f ms  -> %.2f tok/s\n",
                prefill_ms, 32.0 * 1000.0 / prefill_ms);
    std::printf("breakdown: layers %.2f ms, global attn %.2f ms, sliding attn %.2f ms, lm_head %.2f ms\n",
                cfg.layers * layer_decode_ms, 13.0 * global_attn_decode_ms,
                39.0 * sliding_attn_decode_ms, lm_head_ms);
    if (json) {
        std::printf("DATA estimate,decode_ms,%.6f\n", decode_ms);
        std::printf("DATA estimate,prefill_ms,%.6f\n", prefill_ms);
        std::printf("DATA estimate,layer_decode_ms,%.6f\n", layer_decode_ms);
        std::printf("DATA estimate,layer_prefill_ms,%.6f\n", layer_prefill_ms);
        std::printf("DATA estimate,lm_head_ms,%.6f\n", lm_head_ms);
        std::printf("DATA estimate,global_attn_ms,%.6f\n", global_attn_decode_ms);
        std::printf("DATA estimate,sliding_attn_ms,%.6f\n", sliding_attn_decode_ms);
    }

    // -----------------------------------------------------------------------
    // DFlash-2 drafter: one real-shape draft round, measured end to end
    // -----------------------------------------------------------------------
    std::printf("\n== DFlash-2 drafter (synthetic tensors, canonical shapes) ==\n");
    const DrafterConfig drafter_cfg = canonical_drafter_config();
    const double synth_start = now_seconds();
    DrafterWeights drafter_weights = make_synthetic_drafter_weights(drafter_cfg, 0xd1a5);
    const double synth_seconds = now_seconds() - synth_start;
    if (!drafter_weights.validate(error)) {
        std::printf("error: %s\n", error.c_str());
        return 1;
    }
    std::printf("synthetic drafter: %lld layers, hidden %lld, intermediate %lld, vocab %lld, "
                "block %lld, rank %lld, taps %zu (built in %.1f s)\n",
                static_cast<long long>(drafter_cfg.layers),
                static_cast<long long>(drafter_cfg.hidden),
                static_cast<long long>(drafter_cfg.intermediate),
                static_cast<long long>(drafter_cfg.vocab),
                static_cast<long long>(drafter_cfg.block_size),
                static_cast<long long>(drafter_cfg.selector_rank),
                drafter_cfg.target_layer_ids.size(), synth_seconds);

    const double drafter_upload_start = now_seconds();
    Drafter* drafter = create_drafter(drafter_weights, error);
    const double drafter_upload_seconds = now_seconds() - drafter_upload_start;
    if (drafter == nullptr) {
        std::printf("error: %s\n", error.c_str());
        return 1;
    }
    DrafterCache* drafter_cache = create_drafter_cache(drafter_cfg, capacity, error);
    if (drafter_cache == nullptr) {
        std::printf("error: %s\n", error.c_str());
        destroy_drafter(drafter);
        return 1;
    }
    std::printf("drafter on device: %.2f GiB (upload %.1f ms), drafter KV cache %.2f MiB\n",
                static_cast<double>(drafter_bytes(*drafter)) / (1024.0 * 1024.0 * 1024.0),
                drafter_upload_seconds * 1e3,
                static_cast<double>(drafter_cache_bytes(*drafter_cache)) / (1024.0 * 1024.0));

    // The drafter borrows the target's raw embedding and head.
    HostMatrix drafter_embed_host = make_matrix(cfg.vocab, cfg.hidden, 9091);
    HostMatrix drafter_head_host = make_matrix(cfg.vocab, cfg.hidden, 9092);
    UploadedMatrix drafter_embed;
    UploadedMatrix drafter_head;
    if (!upload_matrix(drafter_embed, drafter_embed_host.view, error) ||
        !upload_matrix(drafter_head, drafter_head_host.view, error)) {
        std::printf("error: %s\n", error.c_str());
        return 1;
    }
    const MatrixView drafter_embed_view{drafter_embed.view.rows, drafter_embed.view.cols,
                                        drafter_embed.packed, drafter_embed.scale,
                                        drafter_embed.offset};
    const MatrixView drafter_head_view{drafter_head.view.rows, drafter_head.view.cols,
                                       drafter_head.packed, drafter_head.scale,
                                       drafter_head.offset};

    // Context: the taps the target exposes for a realistic prompt length.
    const int64_t context_rows = 256;
    const int64_t feature = drafter_cfg.feature_width();
    const std::vector<float> context_taps =
        make_data(static_cast<size_t>(context_rows * feature), 51);
    std::vector<float> one_row(context_taps.begin(), context_taps.begin() + feature);
    const Timing append_one = measure([&] {
        if (!drafter_append_context(*drafter, *drafter_cache, one_row, error)) {
            std::printf("error: %s\n", error.c_str());
        }
        drafter_cache_truncate(*drafter_cache, 0);
    }, 0.05, 5);
    const double append_one_ms =
        append_one.seconds * 1e3 / static_cast<double>(append_one.iterations);
    std::vector<float> block_taps(context_taps.begin(),
                                  context_taps.begin() + static_cast<size_t>(16 * feature));
    const Timing append_block = measure([&] {
        if (!drafter_append_context(*drafter, *drafter_cache, block_taps, error)) {
            std::printf("error: %s\n", error.c_str());
        }
        drafter_cache_truncate(*drafter_cache, 0);
    }, 0.05, 5);
    const double append_block_ms =
        append_block.seconds * 1e3 / static_cast<double>(append_block.iterations);
    std::printf("context append: 1 row %.3f ms, 16 rows %.3f ms\n", append_one_ms,
                append_block_ms);
    if (!drafter_append_context(*drafter, *drafter_cache, context_taps, error)) {
        std::printf("error: %s\n", error.c_str());
        return 1;
    }

    double draft_ms_by_width[16] = {0.0};
    for (int64_t width : {1, 3, 7, 15}) {
        std::vector<int32_t> proposals(static_cast<size_t>(width), -1);
        const Timing draft = measure([&] {
            if (!drafter_propose(*drafter, *drafter_cache, drafter_embed_view, drafter_head_view,
                                 7, width, proposals, error)) {
                std::printf("error: %s\n", error.c_str());
            }
        }, 0.05, 5);
        draft_ms_by_width[width] = draft.seconds * 1e3 / static_cast<double>(draft.iterations);
        std::printf("draft 1 round (width %-2lld, %lld context rows): %.3f ms\n",
                    static_cast<long long>(width), static_cast<long long>(context_rows),
                    draft_ms_by_width[width]);
        if (json) {
            std::printf("DATA draft,%lld,%.6f\n", static_cast<long long>(width),
                        draft_ms_by_width[width]);
        }
    }
    std::printf("\nverify estimate for a block of M rows (52 measured layers + measured "
                "attention + measured lm_head, composed like the estimate above):\n");
    for (int64_t rows : {4, 8, 16}) {
        const double verify_ms = cfg.layers * layer_ms_by_rows[rows] +
                                 13.0 * global_attn_ms_by_rows[rows] +
                                 39.0 * sliding_attn_ms_by_rows[rows] + lm_head_ms_by_rows[rows];
        const double round_ms = verify_ms + draft_ms_by_width[rows - 1];
        std::printf("  M=%-2lld verify %.2f ms + draft %.2f ms = round %.2f ms\n",
                    static_cast<long long>(rows), verify_ms, draft_ms_by_width[rows - 1],
                    round_ms);
        if (json) {
            std::printf("DATA verify,%lld,%.6f\n", static_cast<long long>(rows), verify_ms);
            std::printf("DATA round,%lld,%.6f\n", static_cast<long long>(rows), round_ms);
        }
    }
    destroy_drafter_cache(drafter_cache);
    destroy_drafter(drafter);
    free_matrix(drafter_embed);
    free_matrix(drafter_head);
    return 0;
}
