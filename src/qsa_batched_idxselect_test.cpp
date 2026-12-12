#include "uka/prefill_kernels.hpp"
#include "uka/qwen4_kernels.hpp"
#include "uka/tree_indexer_layout.hpp"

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

using namespace uka::kernels;

namespace {

void check(hipError_t e) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(e));
        std::exit(2);
    }
}

template <typename T>
struct Device {
    T* p;
    size_t n;
    explicit Device(size_t size) : n(size) { check(hipMalloc(&p, n * sizeof(T))); }
    explicit Device(const std::vector<T>& v) : Device(v.size()) { put(v); }
    Device(const Device&) = delete;
    void put(const std::vector<T>& v) {
        check(hipMemcpy(p, v.data(), n * sizeof(T), hipMemcpyHostToDevice));
    }
    std::vector<T> get() {
        std::vector<T> v(n);
        check(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
        return v;
    }
    ~Device() { check(hipFree(p)); }
};

bool run_case(int N, bool zero, std::mt19937& rng, int pos0) {
    constexpr int TILES = 256;
    constexpr int TOP_K = 64;
    constexpr int SCORE_STRIDE = TILES;
    constexpr int IDS_STRIDE = kMaxSparseTiles;
    constexpr size_t CACHE_ROWS = size_t(TILES) * 8;

    std::vector<__half> queries(size_t(N) * 4 * 128);
    std::vector<__half> cache(CACHE_ROWS * 128);
    std::uniform_real_distribution<float> dist(-0.75f, 0.75f);
    for (auto& x : queries) x = __float2half(zero ? 0.0f : dist(rng));
    for (auto& x : cache) x = __float2half(zero ? 0.0f : dist(rng));

    std::vector<int32_t> positions(static_cast<size_t>(N));
    for (int n = 0; n < N; ++n) positions[n] = pos0 - (n % 7);

    Device<__half> dq(queries), dc(cache);
    Device<int32_t> dp(positions);
    const size_t score_count = size_t(N) * SCORE_STRIDE;
    const size_t ids_count = size_t(N) * IDS_STRIDE;
    std::vector<float> init_scores(score_count, 17.0f);
    Device<float> dref_scores(init_scores), dbatch_scores(init_scores);
    Device<int32_t> dref_ids(ids_count), dbatch_ids(ids_count);

    for (int n = 0; n < N; ++n) {
        const int n_tiles = positions[n] / 32 + 1;
        launch_qsa_decode_select(dq.p + size_t(n) * 4 * 128, dc.p,
                                 dref_scores.p + size_t(n) * SCORE_STRIDE,
                                 dref_ids.p + size_t(n) * IDS_STRIDE,
                                 n_tiles, TOP_K, nullptr, nullptr);
    }
    launch_qsa_decode_select_batched(dq.p, dc.p, dbatch_scores.p, SCORE_STRIDE,
                                     dbatch_ids.p, IDS_STRIDE, dp.p, N, TOP_K, nullptr);
    check(hipDeviceSynchronize());

    const auto ref_ids = dref_ids.get();
    const auto batch_ids = dbatch_ids.get();
    if (ref_ids != batch_ids) {
        size_t i = 0;
        while (i < ref_ids.size() && ref_ids[i] == batch_ids[i]) ++i;
        std::fprintf(stderr, "FAIL ids N=%d zero=%d first diff %zu (%d != %d)\n",
                     N, int(zero), i, ref_ids[i], batch_ids[i]);
        return false;
    }
    const auto ref_scores = dref_scores.get();
    const auto batch_scores = dbatch_scores.get();
    if (ref_scores != batch_scores) {
        size_t i = 0;
        while (i < ref_scores.size() && ref_scores[i] == batch_scores[i]) ++i;
        std::fprintf(stderr, "FAIL scores N=%d zero=%d first diff %zu (0x%08x != 0x%08x)\n",
                     N, int(zero), i,
                     *reinterpret_cast<const uint32_t*>(&ref_scores[i]),
                     *reinterpret_cast<const uint32_t*>(&batch_scores[i]));
        return false;
    }
    return true;
}

bool run_tree_idx_layout_case(int N, std::mt19937& rng) {
    constexpr int NODE_CAPACITY = 16;
    constexpr int IDX_HD = 128;
    const auto split = uka::tree_indexer_layout(true, 4, IDX_HD, NODE_CAPACITY);
    const auto fused = uka::tree_indexer_layout(false, 4, IDX_HD, NODE_CAPACITY);

    std::uniform_real_distribution<float> dist(-0.75f, 0.75f);
    std::vector<float> q_rows(size_t(N) * split.q_rows);
    std::vector<float> q_norm(IDX_HD);
    for (auto& x : q_rows) x = dist(rng);
    for (auto& x : q_norm) x = 0.5f + std::abs(dist(rng));

    std::vector<float> split_buf(split.total_elements);
    std::vector<float> fused_buf(fused.total_elements);
    for (auto& x : split_buf) x = dist(rng);
    for (auto& x : fused_buf) x = dist(rng);
    std::copy(q_rows.begin(), q_rows.end(), split_buf.begin());
    for (int node = 0; node < N; ++node) {
        std::copy(q_rows.begin() + size_t(node) * split.q_rows,
                  q_rows.begin() + size_t(node + 1) * split.q_rows,
                  fused_buf.begin() + uka::tree_indexer_q_offset(fused, size_t(node)));
    }
    std::vector<int32_t> positions(static_cast<size_t>(N));
    for (int n = 0; n < N; ++n) positions[n] = 4095 - (n % 7);

    Device<float> dsplit(split_buf), dfused(fused_buf), dnorm(q_norm);
    Device<int32_t> dp(positions);
    const size_t out_count = size_t(N) * 4 * IDX_HD;
    Device<__half> dout_split(out_count), dout_fused(out_count);
    launch_qsa_tree_idx_q_norm_rope(dsplit.p, dnorm.p, dout_split.p,
                                    static_cast<int>(split.q_node_stride),
                                    64, dp.p, 10000.0f, 1e-6f, N, nullptr);
    launch_qsa_tree_idx_q_norm_rope(dfused.p, dnorm.p, dout_fused.p,
                                    static_cast<int>(fused.q_node_stride),
                                    64, dp.p, 10000.0f, 1e-6f, N, nullptr);
    check(hipDeviceSynchronize());

    const auto split_out = dout_split.get();
    const auto fused_out = dout_fused.get();
    if (std::memcmp(split_out.data(), fused_out.data(), out_count * sizeof(__half)) != 0) {
        size_t i = 0;
        while (i < out_count && std::memcmp(split_out.data() + i, fused_out.data() + i, sizeof(__half)) == 0) ++i;
        uint16_t a = 0, b = 0;
        std::memcpy(&a, split_out.data() + i, sizeof(a));
        std::memcpy(&b, fused_out.data() + i, sizeof(b));
        std::fprintf(stderr, "FAIL tree idx layout N=%d first diff %zu (0x%04x != 0x%04x)\n",
                     N, i, a, b);
        return false;
    }
    return true;
}

void run_bench() {
    constexpr int N = 6;
    constexpr int TILES = 8192;
    constexpr int TOP_K = 64;
    constexpr int SCORE_STRIDE = TILES;
    constexpr int IDS_STRIDE = kMaxSparseTiles;
    constexpr int POS0 = 262143;
    constexpr int ITERS = 100;
    std::mt19937 rng(712);
    std::uniform_real_distribution<float> dist(-0.75f, 0.75f);
    std::vector<__half> queries(size_t(N) * 4 * 128);
    std::vector<__half> cache(size_t(TILES) * 8 * 128);
    for (auto& x : queries) x = __float2half(dist(rng));
    for (auto& x : cache) x = __float2half(dist(rng));
    std::vector<int32_t> positions(static_cast<size_t>(N));
    for (int n = 0; n < N; ++n) positions[n] = POS0 - (n % 7);
    Device<__half> dq(queries), dc(cache);
    Device<int32_t> dp(positions);
    Device<float> ds(size_t(N) * SCORE_STRIDE);
    Device<int32_t> di(size_t(N) * IDS_STRIDE);

    auto time_ms = [&](bool batched) {
        for (int i = 0; i < 5; ++i) {
            if (batched) {
                launch_qsa_decode_select_batched(dq.p, dc.p, ds.p, SCORE_STRIDE,
                                                 di.p, IDS_STRIDE, dp.p, N, TOP_K, nullptr);
            } else {
                for (int n = 0; n < N; ++n) {
                    launch_qsa_decode_select(dq.p + size_t(n) * 4 * 128, dc.p,
                                             ds.p + size_t(n) * SCORE_STRIDE,
                                             di.p + size_t(n) * IDS_STRIDE,
                                             positions[n] / 32 + 1, TOP_K, nullptr, nullptr);
                }
            }
        }
        check(hipDeviceSynchronize());
        hipEvent_t begin, end;
        check(hipEventCreate(&begin));
        check(hipEventCreate(&end));
        check(hipEventRecord(begin));
        for (int i = 0; i < ITERS; ++i) {
            if (batched) {
                launch_qsa_decode_select_batched(dq.p, dc.p, ds.p, SCORE_STRIDE,
                                                 di.p, IDS_STRIDE, dp.p, N, TOP_K, nullptr);
            } else {
                for (int n = 0; n < N; ++n) {
                    launch_qsa_decode_select(dq.p + size_t(n) * 4 * 128, dc.p,
                                             ds.p + size_t(n) * SCORE_STRIDE,
                                             di.p + size_t(n) * IDS_STRIDE,
                                             positions[n] / 32 + 1, TOP_K, nullptr, nullptr);
                }
            }
        }
        check(hipEventRecord(end));
        check(hipEventSynchronize(end));
        float ms = 0;
        check(hipEventElapsedTime(&ms, begin, end));
        check(hipEventDestroy(begin));
        check(hipEventDestroy(end));
        return ms / ITERS;
    };
    const float serial = time_ms(false);
    const float batched = time_ms(true);
    std::printf("bench N=%d tiles=%d serial=%.3f ms batched=%.3f ms speedup=%.2fx\n",
                N, TILES, serial, batched, serial / batched);
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--bench") == 0) {
        run_bench();
        return 0;
    }
    std::mt19937 rng(9109);
    bool ok = true;
    for (int N : {1, 2, 6, 16}) ok = run_tree_idx_layout_case(N, rng) && ok;
    for (int N : {1, 2, 6, 16}) {
        for (int pos0 : {2047, 4095, 8191}) {
            ok = run_case(N, false, rng, pos0) && ok;
            ok = run_case(N, true, rng, pos0) && ok;
        }
    }
    if (!ok) return 1;
    std::puts("ALL PASS");
    return 0;
}
