#include "uka/prefill_kernels.hpp"
#include "uka/qwen4_kernels.hpp"
#include "uka/twx_loader.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <set>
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
    explicit Device(size_t size) : n(size) { check(hipMalloc(&p, n * sizeof(T)));}
    explicit Device(const std::vector<T>& v) : Device(v.size()) { put(v); }
    Device(const Device&) = delete;
    void put(const std::vector<T>& v) { check(hipMemcpy(p, v.data(), n * sizeof(T), hipMemcpyHostToDevice)); }
    std::vector<T> get() {
        std::vector<T> v(n);
        check(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
        return v;
    }
    ~Device() { check(hipFree(p)); }
};

void put_u32(std::vector<uint8_t>& h, size_t off, uint32_t v) {
    for (int i = 0; i < 4; ++i) h[off + i] = uint8_t((v >> (8 * i)) & 0xff);
}

void mean_rot_cpu(const float* mean, int row, float base, float* out) {
    for (int i = 0; i < 32; ++i) {
        const float inv = std::pow(base, -2.0f * float(i) / 64.0f);
        const float angle = float(row * 4) * inv;
        const float cs = std::cos(angle), sn = std::sin(angle);
        out[i] = mean[i] * cs - mean[i + 32] * sn;
        out[i + 32] = mean[i] * sn + mean[i + 32] * cs;
    }
    for (int i = 64; i < 128; ++i) out[i] = mean[i];
}

int run() {
    constexpr int rows = 4096;
    constexpr int tiles = 512;
    constexpr int top_k = 64;
    constexpr float base = 10000.0f;
    std::mt19937 rng(3927);
    std::uniform_real_distribution<float> dist(-0.35f, 0.35f);

    std::vector<float> mean(128), proj_a(64 * 128), proj_b(128 * 64), proj_bt(64 * 128);
    for (auto& x : mean) x = dist(rng);
    for (auto& x : proj_a) x = dist(rng) * 0.2f;
    for (auto& x : proj_b) x = dist(rng) * 0.2f;
    for (int d = 0; d < 128; ++d)
        for (int p = 0; p < 64; ++p) proj_bt[p * 128 + d] = proj_b[d * 64 + p];

    // Write and re-load a minimal synthetic TWX1 file, exercising the same fail-closed parser
    // used by the engine before the parameters are uploaded to the GPU.
    std::vector<uint8_t> header(64, 0);
    std::memcpy(header.data(), "TWX1", 4);
    put_u32(header, 4, 1);
    for (int i = 0; i < 32; ++i) header[8 + i] = uint8_t(i);
    put_u32(header, 40, 1); put_u32(header, 44, 128); put_u32(header, 48, 64);
    put_u32(header, 52, 64); put_u32(header, 56, 2);
    {
        std::ofstream f("uka-qsa-twindex-test.twx", std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(header.data()), header.size());
        auto write_vec = [&](const std::vector<float>& v) {
            f.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(float));
        };
        write_vec(mean); write_vec(proj_a); write_vec(proj_b);
    }
    std::array<uint8_t, 32> sha{};
    for (int i = 0; i < 32; ++i) sha[i] = uint8_t(i);
    auto twx = uka::TwxModel::load("uka-qsa-twindex-test.twx", {
        .expected_layers = 1, .expected_dim = 128, .expected_rot = 64,
        .expected_proj = 64, .expected_flags = 2, .expected_indexer_sha256 = sha,
    });
    if (!twx) {
        std::fprintf(stderr, "FAIL synthetic TWX1 load: %s\n", twx.error().c_str());
        return 1;
    }
    const auto layer = twx->layer(0);
    if (!layer || std::memcmp(layer->mean.data(), mean.data(), mean.size() * 4) != 0 ||
        std::memcmp(layer->projection.data(), proj_a.data(), proj_a.size() * 4) != 0 ||
        std::memcmp(layer->synthesis.data(), proj_b.data(), proj_b.size() * 4) != 0) {
        std::fprintf(stderr, "FAIL synthetic TWX1 body roundtrip\n");
        return 1;
    }

    std::vector<__half> keys(size_t(rows) * 128), query(4 * 128);
    for (auto& x : keys) x = __float2half(dist(rng));
    for (auto& x : query) x = __float2half(dist(rng));

    Device<__half> dkeys(keys), dquery(query);
    Device<float> dmean(mean), dproj_a(proj_a), dproj_bt(proj_bt);
    Device<float> dmean1(size_t(rows) * 128), dmean2(size_t(rows) * 128);
    Device<__half> dcode1(size_t(rows) * 64), dcode2(size_t(rows) * 64);
    Device<float> dqproj1(4 * 64), dqproj2(4 * 64);

    // A chunk may start and end in the middle of different pools. Compare
    // every live row to the old per-position append, including FP16 rounding.
    {
        constexpr int count = 23, stride = 640, pools = (count + 3) / 4;
        std::vector<float> raw(count * stride);
        for (int i = 0; i < count * stride; ++i) raw[i] = __half2float(keys[i]);
        std::vector<int32_t> positions(count);
        for (int i = 0; i < count; ++i) positions[i] = i;
        Device<float> input(raw), norm(std::vector<float>(128, 1.0f));
        Device<int32_t> pos(positions);
        Device<__half> serial(pools * 128), batch(pools * 128);
        int first = 0;
        for (int end : {1, 7, 8, 10, 21, count}) {
            for (int i = first; i < end; ++i) {
                launch_qsa_decode_pool_key(input.p + i * stride, norm.p, serial.p, pos.p + i,
                                           64, base, 1e-6f, nullptr);
                launch_qsa_twx_append(serial.p, dmean1.p, dcode1.p, dmean.p, dproj_a.p,
                                      0, 1, base, nullptr, pos.p + i);
            }
            const int live = (end + 3) / 4;
            launch_qsa_prefill_pool_keys(input.p + first * stride, norm.p, batch.p,
                                         pos.p + first, end - first, stride, 64, base, 1e-6f, nullptr);
            launch_qsa_twx_append(batch.p, dmean2.p, dcode2.p, dmean.p, dproj_a.p,
                                  first / 4, live - first / 4, base, nullptr);
            if (std::memcmp(serial.get().data(), batch.get().data(), live * 128 * sizeof(__half)) ||
                std::memcmp(dmean1.get().data(), dmean2.get().data(), live * 128 * sizeof(float)) ||
                std::memcmp(dcode1.get().data(), dcode2.get().data(), live * 64 * sizeof(__half))) {
                std::fprintf(stderr, "FAIL TWX batch parity at %d..%d\n", first, end);
                return 1;
            }
            first = end;
        }
    }

    launch_qsa_twx_append(dkeys.p, dmean1.p, dcode1.p, dmean.p, dproj_a.p, 0, rows, base, nullptr);
    launch_qsa_twx_append(dkeys.p, dmean2.p, dcode2.p, dmean.p, dproj_a.p, 0, rows, base, nullptr);
    launch_qsa_twx_query(dquery.p, dproj_bt.p, dqproj1.p, nullptr);
    launch_qsa_twx_query(dquery.p, dproj_bt.p, dqproj2.p, nullptr);
    check(hipDeviceSynchronize());

    const auto mean1 = dmean1.get(), mean2 = dmean2.get();
    const auto code1h = dcode1.get(), code2h = dcode2.get();
    const auto qp1 = dqproj1.get(), qp2 = dqproj2.get();
    if (mean1 != mean2 || code1h != code2h || qp1 != qp2) {
        std::fprintf(stderr, "FAIL repeated append/query bitwise determinism\n");
        return 1;
    }

    std::vector<float> ref_mean(size_t(rows) * 128), ref_code_f(size_t(rows) * 64);
    double max_mean_err = 0.0, max_code_err = 0.0;
    for (int r = 0; r < rows; ++r) {
        mean_rot_cpu(mean.data(), r, base, ref_mean.data() + size_t(r) * 128);
        for (int d = 0; d < 128; ++d)
            max_mean_err = std::max(max_mean_err, double(std::fabs(mean1[size_t(r) * 128 + d] - ref_mean[size_t(r) * 128 + d])));
        for (int p = 0; p < 64; ++p) {
            float acc = 0.0f;
            for (int d = 0; d < 128; ++d)
                acc += (__half2float(keys[size_t(r) * 128 + d]) - ref_mean[size_t(r) * 128 + d]) * proj_a[p * 128 + d];
            ref_code_f[size_t(r) * 64 + p] = acc;
            max_code_err = std::max(max_code_err, double(std::fabs(__half2float(code1h[size_t(r) * 64 + p]) - acc)));
        }
    }
    if (max_mean_err > 2e-4 || max_code_err > 4e-2) {
        std::fprintf(stderr, "FAIL CPU append parity mean_err=%g code_err=%g\n", max_mean_err, max_code_err);
        return 1;
    }

    double max_qp_err = 0.0;
    std::vector<float> ref_qp(4 * 64);
    for (int h = 0; h < 4; ++h) for (int p = 0; p < 64; ++p) {
        float acc = 0.0f;
        for (int d = 0; d < 128; ++d) acc += __half2float(query[h * 128 + d]) * proj_bt[p * 128 + d];
        ref_qp[h * 64 + p] = acc;
        max_qp_err = std::max(max_qp_err, double(std::fabs(qp1[h * 64 + p] - acc)));
    }
    if (max_qp_err > 2e-3) {
        std::fprintf(stderr, "FAIL CPU query projection parity err=%g\n", max_qp_err);
        return 1;
    }

    // Sink and local tiles bypass scoring. Distinct sentinels expose missing writes.
    Device<float> ds1(std::vector<float>(tiles, -1.0f));
    Device<float> ds2(std::vector<float>(tiles, -2.0f));
    launch_qsa_twx_tile_scores(dquery.p, dqproj1.p, dmean1.p, dcode1.p, ds1.p, tiles, nullptr, top_k, nullptr);
    launch_qsa_twx_tile_scores(dquery.p, dqproj2.p, dmean2.p, dcode2.p, ds2.p, tiles, nullptr, top_k, nullptr);
    check(hipDeviceSynchronize());
    const auto s1 = ds1.get(), s2 = ds2.get();
    for (int t = 0; t < tiles; ++t) {
        const bool scored = t >= 8 && t < tiles - 32;
        const bool valid = scored
            ? std::isfinite(s1[t]) && s1[t] >= 0 && std::memcmp(&s1[t], &s2[t], sizeof(float)) == 0
            : s1[t] == -1.0f && s2[t] == -2.0f;
        if (!valid) {
            std::fprintf(stderr, "FAIL scan %s tile=%d first=%a second=%a\n",
                         scored ? "determinism" : "guard", t, s1[t], s2[t]);
            return 1;
        }
    }

    double max_score_err = 0.0;
    std::vector<float> ref_score(tiles, 0.0f);
    for (int t = 8; t < tiles - 32; ++t) {
        float best = -1e30f;
        for (int kr = 0; kr < 8; ++kr) {
            const int row = t * 8 + kr;
            float sum = 0.0f;
            for (int h = 0; h < 4; ++h) {
                float dot = 0.0f;
                for (int d = 0; d < 128; ++d)
                    dot += __half2float(query[h * 128 + d]) * ref_mean[size_t(row) * 128 + d];
                for (int p = 0; p < 64; ++p)
                    dot += ref_qp[h * 64 + p] * __half2float(__float2half(ref_code_f[size_t(row) * 64 + p]));
                sum += std::max(0.0f, dot);
            }
            best = std::max(best, sum);
        }
        ref_score[t] = best;
        max_score_err = std::max(max_score_err, double(std::fabs(s1[t] - best)));
    }
    if (max_score_err > 8e-2) {
        std::fprintf(stderr, "FAIL CPU scan parity err=%g\n", max_score_err);
        return 1;
    }

    Device<float> dsel1(tiles), dsel2(tiles);
    dsel1.put(s1); dsel2.put(s1);
    Device<int32_t> did1(40 + top_k), did2(40 + top_k);
    launch_qsa_decode_select_tiles_only(dsel1.p, did1.p, tiles, top_k, nullptr);
    launch_qsa_decode_select_tiles_only(dsel2.p, did2.p, tiles, top_k, nullptr);
    check(hipDeviceSynchronize());
    const auto id1 = did1.get(), id2 = did2.get();
    if (id1 != id2) {
        std::fprintf(stderr, "FAIL repeated Top-K selection bitwise determinism\n");
        return 1;
    }
    std::set<int> gpu_mid(id1.begin() + 8, id1.begin() + 8 + top_k);
    std::vector<int> order;
    for (int t = 8; t < tiles - 32; ++t) order.push_back(t);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        if (ref_score[a] != ref_score[b]) return ref_score[a] > ref_score[b];
        return a < b;
    });
    std::set<int> cpu_mid(order.begin(), order.begin() + top_k);
    if (gpu_mid != cpu_mid) {
        std::fprintf(stderr, "FAIL Top-K selected middle tile set mismatch\n");
        return 1;
    }

    // Stage-1 coarse candidates -> stage-2 exact native-indexer rescoring.
    constexpr int cand_count = 160;
    Device<float> dcoarse(tiles), dcand_scores(256);
    dcoarse.put(s1);
    Device<int32_t> dcandidates(256), dfinal(kMaxSparseTiles);
    launch_qsa_twx_select_candidates(dcoarse.p, dcandidates.p, tiles, cand_count, nullptr);
    launch_qsa_twx_rescore_candidates(dquery.p, dkeys.p, dcandidates.p, dcand_scores.p, cand_count, nullptr);
    const auto exact_reference = dcand_scores.get();
    launch_qsa_twx_select_final(dcand_scores.p, dcandidates.p, dfinal.p, tiles, top_k, cand_count, nullptr);
    check(hipDeviceSynchronize());
    const auto gpu_candidates = dcandidates.get();
    const auto final_ids = dfinal.get();

    std::vector<float> exact_score(tiles, 0.0f);
    for (int t = 8; t < tiles - 32; ++t) {
        float best = -1e30f;
        for (int kr = 0; kr < 8; ++kr) {
            const int row = t * 8 + kr;
            float sum = 0.0f;
            for (int h = 0; h < 4; ++h) {
                float dot = 0.0f;
                for (int d = 0; d < 128; ++d)
                    dot += __half2float(query[h * 128 + d]) * __half2float(keys[size_t(row) * 128 + d]);
                sum += std::max(0.0f, dot);
            }
            best = std::max(best, sum);
        }
        exact_score[t] = best;
    }
    std::set<int> cpu_candidates(order.begin(), order.begin() + cand_count);
    std::vector<int> cand_order;
    for (int t : cpu_candidates) cand_order.push_back(t);
    std::sort(cand_order.begin(), cand_order.end(), [&](int a, int b) {
        if (exact_score[a] != exact_score[b]) return exact_score[a] > exact_score[b];
        return a < b;
    });
    std::set<int> cpu_final(cand_order.begin(), cand_order.begin() + top_k);
    std::set<int> gpu_final(final_ids.begin() + 8, final_ids.begin() + 8 + top_k);
    for (int i = 0; i < cand_count; ++i) {
        if (!cpu_candidates.count(gpu_candidates[i])) {
            std::fprintf(stderr, "FAIL stage-1 candidate set mismatch\n");
            return 1;
        }
    }
    if (gpu_final != cpu_final) {
        std::fprintf(stderr, "FAIL stage-2 exact-rescored tile set mismatch\n");
        return 1;
    }

    // Compare ordered IDs to the original dynamic decode reduction. In
    // particular, ties must preserve wave, lane and scan order across 8K
    // tiles, and the final IDs must still follow candidate-array order.
    for (int n : {4097, 8193, 8224}) {
        Device<float> scores(n), reference(n);
        Device<int32_t> pos(1), expected(256), actual(256);
        pos.put({32 * (n - 1)});
        for (int bins : {1, 7, 1024}) {
            std::vector<float> values(n);
            for (auto& value : values) value = float(rng() % bins);
            scores.put(values);
            reference.put(values);
            launch_qsa_twx_select_candidates(reference.p, expected.p, n, cand_count, nullptr, pos.p);
            launch_qsa_twx_select_candidates(scores.p, actual.p, n, cand_count, nullptr);
            const auto a = expected.get(), b = actual.get();
            if (!std::equal(a.begin(), a.begin() + cand_count, b.begin())) {
                std::fprintf(stderr, "FAIL ordered TWX decode candidates tiles=%d bins=%d\n", n, bins);
                return 1;
            }
            scores.put(values);
            reference.put(values);
            launch_qsa_twx_select_final(reference.p, expected.p, dcandidates.p, n, top_k, cand_count, nullptr, pos.p);
            launch_qsa_twx_select_final(scores.p, actual.p, dfinal.p, n, top_k, cand_count, nullptr);
            const auto x = dcandidates.get(), y = dfinal.get();
            if (!std::equal(x.begin(), x.begin() + 40 + top_k, y.begin())) {
                std::fprintf(stderr, "FAIL ordered TWX decode final tiles=%d bins=%d\n", n, bins);
                return 1;
            }
        }
    }

    // Replay the production selection and gather with tied scores in both
    // stages. Scatter high scores across lanes, including the second scan
    // of a lane. The exact query is zero so final ties must use absolute IDs.
    {
        constexpr int selected = 40 + top_k, heads = 2, tail = 39;
        constexpr int start = tiles * 32, stride = start + tail + 5;
        constexpr int packed = selected * 32 + tail;
        std::vector<float> scores(tiles, 0.0f);
        for (int i = 8; i < tiles - 32; i += 5) scores[i] = 1.0f;
        Device<float> source(scores);
        Device<__half> zero(std::vector<__half>(4 * 128, __float2half(0.0f)));
        std::vector<__half> data(heads * stride * 256);
        for (size_t i = 0; i < data.size(); ++i) data[i] = __float2half(float(i % 2039));
        Device<__half> k(data);
        std::reverse(data.begin(), data.end());
        Device<__half> v(data), sk(heads * packed * 256), sv(heads * packed * 256);
        hipStream_t stream;
        hipGraph_t graph;
        hipGraphExec_t exec;
        check(hipStreamCreate(&stream));
        check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        check(hipMemcpyAsync(dcoarse.p, source.p, tiles * sizeof(float), hipMemcpyDeviceToDevice, stream));
        launch_qsa_twx_prefill_select(zero.p, dkeys.p, dcoarse.p, dcandidates.p,
                                      dcand_scores.p, dfinal.p, tiles, top_k, cand_count, stream);
        launch_qsa_prefill_gather(k.p, v.p, sk.p, sv.p, dfinal.p, selected, heads,
                                  stride, start, start + tail, stream);
        check(hipStreamEndCapture(stream, &graph));
        check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
        });
        order.resize(cand_count);
        std::sort(order.begin(), order.end());
        for (int repeat = 0; repeat < 2; ++repeat) {
            check(hipGraphLaunch(exec, stream));
            check(hipStreamSynchronize(stream));
            const auto candidates = dcandidates.get(), ids = dfinal.get();
            if (!std::equal(order.begin(), order.end(), candidates.begin())) {
                std::fprintf(stderr, "FAIL TWX prefill candidate tie order\n");
                return 1;
            }
            for (int i = 0; i < selected; ++i) {
                const int expected = i < 8 ? i : i < 8 + top_k ? order[i - 8] : tiles - selected + i;
                if (ids[i] != expected) {
                    std::fprintf(stderr, "FAIL TWX prefill tile %d got %d expected %d\n", i, ids[i], expected);
                    return 1;
                }
            }
            const auto keys_out = sk.get(), values_out = sv.get();
            for (int h = 0; h < heads; ++h) for (int row = 0; row < packed; ++row) {
                const int src = row < selected * 32 ? ids[row / 32] * 32 + row % 32
                                                     : start + row - selected * 32;
                for (int c = 0; c < 256; ++c) {
                    const int in = (h * stride + src) * 256 + c, out = (h * packed + row) * 256 + c;
                    if (keys_out[out] != data[data.size() - 1 - in] || values_out[out] != data[in]) {
                        std::fprintf(stderr, "FAIL TWX prefill gather head=%d row=%d col=%d\n", h, row, c);
                        return 1;
                    }
                }
            }
        }
        check(hipGraphExecDestroy(exec));
        check(hipGraphDestroy(graph));
        check(hipStreamDestroy(stream));
    }

    // Below the sparse tile budget the selector must be an identity mapping, matching
    // the native exact-indexer path instead of dropping unselected middle tiles.
    constexpr int small_tiles = 40 + top_k;
    Device<int32_t> dsmall(kMaxSparseTiles);
    launch_qsa_twx_select_final(dcand_scores.p, dcandidates.p, dsmall.p, small_tiles, top_k, cand_count, nullptr);
    check(hipDeviceSynchronize());
    const auto small_ids = dsmall.get();
    for (int i = 0; i < small_tiles; ++i) {
        if (small_ids[i] != i) {
            std::fprintf(stderr, "FAIL sub-budget identity tile selection\n");
            return 1;
        }
    }
    // Verify staging at a nonzero offset and compare both GPUs on the same
    // rounded inputs. No pointer owned by the primary crosses the device switch.
    launch_qsa_twx_stage(dkeys.p, dmean2.p, dcode2.p, dmean.p, dproj_a.p,
                         17, 257, base, nullptr, nullptr);
    if (std::memcmp(dmean2.get().data(), mean1.data() + 17 * 128, 257 * 128 * sizeof(float)) ||
        std::memcmp(dcode2.get().data(), code1h.data() + 17 * 64, 257 * 64 * sizeof(__half))) {
        std::fprintf(stderr, "FAIL TWX staged rows\n");
        return 1;
    }
    int devices = 0;
    check(hipGetDeviceCount(&devices));
    if (devices >= 2) {
        check(hipSetDevice(1));
        {
            Device<__half> q(query), codes(code1h), helper_keys(keys);
            Device<int32_t> candidates(gpu_candidates), selected(kMaxSparseTiles);
            Device<float> exact(cand_count);
            launch_qsa_twx_rescore_candidates(q.p, helper_keys.p, candidates.p, exact.p, cand_count, nullptr);
            if (std::memcmp(exact.get().data(), exact_reference.data(), cand_count * sizeof(float))) {
                std::fprintf(stderr, "FAIL TWX cross-device FP16 rescore\n");
                return 1;
            }
            launch_qsa_twx_select_final(exact.p, candidates.p, selected.p, tiles, top_k, cand_count, nullptr);
            if (std::memcmp(selected.get().data(), final_ids.data(), (40 + top_k) * sizeof(int32_t))) {
                std::fprintf(stderr, "FAIL TWX cross-device final IDs\n");
                return 1;
            }
            Device<float> proj(qp1), means(mean1), scores(std::vector<float>(tiles, -1.0f));
            launch_qsa_twx_tile_scores(q.p, proj.p, means.p, codes.p, scores.p, tiles, nullptr, top_k, nullptr);
            if (std::memcmp(scores.get().data(), s1.data(), tiles * sizeof(float))) {
                std::fprintf(stderr, "FAIL TWX cross-device scores\n");
                return 1;
            }
        }
        check(hipSetDevice(0));
        constexpr int n = 32768, count = 160;
        for (int bins : {1, 7, 1000000}) {
            std::vector<float> values(n);
            std::mt19937 gen(42);
            for (float& v : values) v = float(gen() % bins);
            Device<float> reference(values);
            Device<int32_t> expected(count);
            launch_qsa_twx_select_candidates(reference.p, expected.p, n, count, nullptr);
            auto decode = expected.get();
            std::vector<int> prefill;
            for (int i = 8; i < n - 32; ++i) prefill.push_back(i);
            std::stable_sort(prefill.begin(), prefill.end(), [&](int a, int b) { return values[a] > values[b]; });
            prefill.resize(count);
            std::sort(prefill.begin(), prefill.end());
            check(hipSetDevice(1));
            {
                Device<float> source(values), work(n);
                Device<int32_t> actual(count);
                hipStream_t stream;
                check(hipStreamCreate(&stream));
                for (bool pf : {false, true}) {
                    hipGraph_t graph;
                    hipGraphExec_t exec;
                    check(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
                    check(hipMemcpyAsync(work.p, source.p, n * sizeof(float), hipMemcpyDeviceToDevice, stream));
                    launch_qsa_twx_helper_select(work.p, actual.p, n, count, pf, stream);
                    check(hipStreamEndCapture(stream, &graph));
                    check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                    for (int repeat = 0; repeat < 2; ++repeat) {
                        check(hipGraphLaunch(exec, stream));
                        check(hipStreamSynchronize(stream));
                        if (actual.get() != (pf ? prefill : decode)) {
                            std::fprintf(stderr, "FAIL TWX helper graph bins=%d prefill=%d\n", bins, int(pf));
                            return 1;
                        }
                    }
                    check(hipGraphExecDestroy(exec));
                    check(hipGraphDestroy(graph));
                }
                check(hipStreamDestroy(stream));
            }
            check(hipSetDevice(0));
        }
        std::printf("TWX two-device score and 32768-tile graph parity verified\n");
    }

    std::puts("ALL PASS");
    return 0;
}

} // namespace

int main() { return run(); }
