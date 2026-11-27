#include "uka/hip_runtime.hpp"
#include "uka/kernels.hpp"
#include "uka/quant.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

double elapsed_ms(std::chrono::steady_clock::time_point t0, std::chrono::steady_clock::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

void bench_gemv_on_device(int dev_id, const char* label, hipStream_t stream) {
    hipSetDevice(dev_id);
    constexpr int K = 2560;
    constexpr int N = 6144;
    constexpr int iters = 100;

    const size_t bytes_q4k = uka::tensor_nbytes(uka::TensorType::Q4_K, K, N);
    const size_t bytes_q80 = uka::tensor_nbytes(uka::TensorType::Q8_0, K, N);
    const size_t bytes_q51 = uka::tensor_nbytes(uka::TensorType::Q5_1, K, N);

    void *d_q4k = nullptr, *d_q80 = nullptr, *d_q51 = nullptr, *d_uka_q8 = nullptr;
    float *d_x = nullptr, *d_y = nullptr, *d_xd = nullptr;
    int8_t *d_xq = nullptr;
    hipMalloc(&d_q4k, bytes_q4k);
    hipMalloc(&d_q80, bytes_q80);
    hipMalloc(&d_q51, bytes_q51);
    hipMalloc(&d_uka_q8, bytes_q80);
    hipMalloc(&d_x, K * sizeof(float));
    hipMalloc(&d_y, N * sizeof(float));
    hipMalloc(&d_xq, K * sizeof(int8_t));
    hipMalloc(&d_xd, (K / 32) * sizeof(float));
    hipMemset(d_q4k, 0x33, bytes_q4k);
    hipMemset(d_q80, 0x11, bytes_q80);
    hipMemset(d_q51, 0x22, bytes_q51);
    hipMemset(d_x,   0x3c, K * sizeof(float));
    uka::kernels::launch_repack_q8_0_to_uka_q8(d_q80, d_uka_q8, N, K, stream);
    hipStreamSynchronize(stream);

    auto run_one = [&](const char* qname, size_t nbytes, auto fn) {
        for (int i = 0; i < 10; ++i) fn();
        hipStreamSynchronize(stream);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) fn();
        hipStreamSynchronize(stream);
        auto t1 = std::chrono::steady_clock::now();
        double ms = elapsed_ms(t0, t1) / iters;
        double gbps = (double(nbytes) / 1e9) / (ms / 1e3);
        std::printf("  [%s] GEMV %-6s (%dx%d, %.2f MiB): %6.3f ms  |  %6.1f GB/s\n",
                    label, qname, N, K, nbytes / (1024.0 * 1024.0), ms, gbps);
    };

    run_one("Q4_K",   bytes_q4k, [&] { uka::kernels::launch_gemv_q4_k(d_q4k, d_x, d_y, N, K, stream); });
    run_one("Q5_1",   bytes_q51, [&] { uka::kernels::launch_gemv_q5_1(d_q51, d_x, d_y, N, K, stream); });
    run_one("Q8_0",   bytes_q80, [&] { uka::kernels::launch_gemv_q8_0(d_q80, d_x, d_y, N, K, stream); });
    run_one("UKA_Q8", bytes_q80, [&] { uka::kernels::launch_gemv_uka_q8(d_uka_q8, d_x, d_xq, d_xd, d_y, N, K, stream); });

    hipFree(d_q4k);
    hipFree(d_q80);
    hipFree(d_q51);
    hipFree(d_uka_q8);
    hipFree(d_x);
    hipFree(d_y);
    hipFree(d_xq);
    hipFree(d_xd);
}

void bench_8060s_cold_moe(const uka::UkaRuntime& rt) {
    if (!rt.has_helper()) return;
    hipSetDevice(rt.helper().id);
    hipStream_t st = rt.helper_stream();

    constexpr int H = 2560;
    constexpr int FFN = 640;
    constexpr int n_experts_alloc = 64; // sample slice of UMA-resident experts
    constexpr int k_cold = 10;
    constexpr int iters = 100;

    const size_t gate_bytes = uka::tensor_nbytes(uka::TensorType::Q4_K, H, uint64_t(FFN) * n_experts_alloc);
    const size_t up_bytes   = gate_bytes;
    const size_t down_bytes = uka::tensor_nbytes(uka::TensorType::Q5_1, FFN, uint64_t(H) * n_experts_alloc);

    uka::SharedBuffer w_gate, w_up, w_down, x_shared, out_shared, meta_shared;
    std::string err;
    w_gate.alloc(gate_bytes, err);
    w_up.alloc(up_bytes, err);
    w_down.alloc(down_bytes, err);
    x_shared.alloc(H * sizeof(__half), err);
    out_shared.alloc(H * sizeof(__half), err);
    meta_shared.alloc(k_cold * (sizeof(int32_t) + sizeof(float)), err);

    std::memset(w_gate.host_ptr, 0x22, gate_bytes);
    std::memset(w_up.host_ptr,   0x22, up_bytes);
    std::memset(w_down.host_ptr, 0x11, down_bytes);
    std::memset(x_shared.host_ptr, 0, H * sizeof(__half));

    auto* eids = static_cast<int32_t*>(meta_shared.host_ptr);
    auto* ewts = reinterpret_cast<float*>(eids + k_cold);
    for (int i = 0; i < k_cold; ++i) {
        eids[i] = (i * 5) % n_experts_alloc;
        ewts[i] = 0.1f;
    }

    float* d_inter = nullptr;
    hipMalloc(&d_inter, k_cold * FFN * sizeof(float));

    for (int i = 0; i < 10; ++i) {
        uka::kernels::launch_fused_cold_moe_q4k_q51(
            w_gate.host_ptr, w_up.host_ptr, w_down.host_ptr,
            static_cast<const __half*>(x_shared.host_ptr),
            eids, ewts, d_inter,
            static_cast<__half*>(out_shared.host_ptr),
            H, FFN, k_cold, st);
    }
    hipStreamSynchronize(st);

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        uka::kernels::launch_fused_cold_moe_q4k_q51(
            w_gate.host_ptr, w_up.host_ptr, w_down.host_ptr,
            static_cast<const __half*>(x_shared.host_ptr),
            eids, ewts, d_inter,
            static_cast<__half*>(out_shared.host_ptr),
            H, FFN, k_cold, st);
    }
    hipStreamSynchronize(st);
    auto t1 = std::chrono::steady_clock::now();

    const double ms = elapsed_ms(t0, t1) / iters;
    const double bytes_read = k_cold * (
        double(uka::tensor_nbytes(uka::TensorType::Q4_K, H, FFN)) * 2.0 +
        double(uka::tensor_nbytes(uka::TensorType::Q5_1, FFN, H)));
    const double gbps = (bytes_read / 1e9) / (ms / 1e3);
    std::printf("  [8060S UMA] Fused Cold-MoE (k=%d, H=%d, FFN=%d, %.2f MiB read): %6.3f ms  |  %6.1f GB/s  (OCuLink return: %zu B)\n",
                k_cold, H, FFN, bytes_read / (1024.0 * 1024.0), ms, gbps, H * sizeof(__half));

    hipFree(d_inter);
}

void bench_8060s_128k_splitk_attn(const uka::UkaRuntime& rt) {
    if (!rt.has_helper()) return;
    hipSetDevice(rt.helper().id);
    hipStream_t st = rt.helper_stream();

    // Qwen3.8-Flash-Next QSA dimensions: 24 Q heads, 2 KV heads, head_dim = 256
    // 128K context with 32K hot on R9700 -> 96K cold KV on 8060S UMA per full-attn layer
    constexpr int n_q_heads  = 24;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim   = 256;
    constexpr int kv_len     = 96 * 1024; // 96K cold KV
    constexpr int n_splits   = 64;
    constexpr int iters      = 30;

    const size_t kv_bytes = size_t(n_kv_heads) * kv_len * head_dim * sizeof(__half);
    uka::SharedBuffer k_uma, v_uma, q_shared, out_shared, meta_shared;
    std::string err;
    if (!k_uma.alloc(kv_bytes, err) || !v_uma.alloc(kv_bytes, err)) {
        std::printf("  [8060S UMA] Split-K 128K alloc failed: %s\n", err.c_str());
        return;
    }
    q_shared.alloc(n_q_heads * head_dim * sizeof(__half), err);
    out_shared.alloc(n_q_heads * head_dim * sizeof(__half), err);
    meta_shared.alloc(n_q_heads * 2 * sizeof(float), err);

    std::memset(k_uma.host_ptr, 0x38, kv_bytes);
    std::memset(v_uma.host_ptr, 0x38, kv_bytes);
    std::memset(q_shared.host_ptr, 0x3c, n_q_heads * head_dim * sizeof(__half));

    float *d_split_out = nullptr, *d_split_lse = nullptr, *d_split_max = nullptr;
    hipMalloc(&d_split_out, size_t(n_q_heads) * n_splits * head_dim * sizeof(float));
    hipMalloc(&d_split_lse, size_t(n_q_heads) * n_splits * sizeof(float));
    hipMalloc(&d_split_max, size_t(n_q_heads) * n_splits * sizeof(float));

    auto* final_lse = static_cast<float*>(meta_shared.host_ptr);
    auto* final_max = final_lse + n_q_heads;
    const float scale = 1.0f / std::sqrt(float(head_dim));

    for (int i = 0; i < 5; ++i) {
        uka::kernels::launch_uma_splitk_flash_decode(
            static_cast<const __half*>(q_shared.host_ptr),
            static_cast<const __half*>(k_uma.host_ptr),
            static_cast<const __half*>(v_uma.host_ptr),
            d_split_out, d_split_lse, d_split_max,
            static_cast<__half*>(out_shared.host_ptr),
            final_lse, final_max,
            n_q_heads, n_kv_heads, head_dim, kv_len, n_splits, scale, st);
    }
    hipStreamSynchronize(st);

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        uka::kernels::launch_uma_splitk_flash_decode(
            static_cast<const __half*>(q_shared.host_ptr),
            static_cast<const __half*>(k_uma.host_ptr),
            static_cast<const __half*>(v_uma.host_ptr),
            d_split_out, d_split_lse, d_split_max,
            static_cast<__half*>(out_shared.host_ptr),
            final_lse, final_max,
            n_q_heads, n_kv_heads, head_dim, kv_len, n_splits, scale, st);
    }
    hipStreamSynchronize(st);
    auto t1 = std::chrono::steady_clock::now();

    const double ms_per_layer = elapsed_ms(t0, t1) / iters;
    const double total_kv_mib = (2.0 * kv_bytes) / (1024.0 * 1024.0);
    const double gbps = (2.0 * kv_bytes / 1e9) / (ms_per_layer / 1e3);
    const size_t return_bytes = n_q_heads * head_dim * sizeof(__half) + n_q_heads * 2 * sizeof(float);
    std::printf("  [8060S UMA] Split-K FlashDecode (96K Cold KV = %.1f MiB/layer): %6.3f ms/layer (%5.2f ms x 12 layers) | %5.1f GB/s\n",
                total_kv_mib, ms_per_layer, ms_per_layer * 12.0, gbps);
    std::printf("              OCuLink return payload: %zu B/layer (vs 227 MiB streaming = ~31.5 ms)\n",
                return_bytes);

    hipFree(d_split_out);
    hipFree(d_split_lse);
    hipFree(d_split_max);
}

} // namespace

int main() {
    uka::UkaRuntime rt;
    std::string err;
    if (!rt.init(err)) {
        std::fprintf(stderr, "[uka-bench] Runtime init failed: %s\n", err.c_str());
        return 1;
    }

    std::printf("=== Uka Phase 0 Hardware Microbenchmark ===\n");
    std::printf("Primary GPU: [%d] %s (%s, %d CU, %.2f GiB VRAM)\n",
                rt.primary().id, rt.primary().name.c_str(), rt.primary().arch.c_str(),
                rt.primary().cu_count, rt.primary().vram_bytes / (1024.0 * 1024.0 * 1024.0));
    if (rt.has_helper()) {
        std::printf("Helper  GPU: [%d] %s (%s, %d CU, UMA)\n",
                    rt.helper().id, rt.helper().name.c_str(), rt.helper().arch.c_str(),
                    rt.helper().cu_count);
    }

    std::printf("\n--- 1. Wave32 Quantized GEMV Bandwidth ---\n");
    bench_gemv_on_device(rt.primary().id, "R9700 VRAM", rt.primary_stream());
    if (rt.has_helper()) {
        bench_gemv_on_device(rt.helper().id, "8060S UMA ", rt.helper_stream());
    }

    std::printf("\n--- 2. 8060S UMA Zero-Copy Fused Cold-MoE ---\n");
    bench_8060s_cold_moe(rt);

    std::printf("\n--- 3. 8060S UMA-Side 128K Split-K FlashDecoding ---\n");
    bench_8060s_128k_splitk_attn(rt);

    return 0;
}
