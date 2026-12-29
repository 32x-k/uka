// Differential gpu-smoke for the opt-in MIX1 8060S KV offload path.
// The GPU mode validates three mechanics that are otherwise invisible to CPU
// tests: coherent UMA cache access from both devices, cross-device event
// ordering, bitwise sparse-attention parity, and speculative scratch commit.

#include "uka/hip_runtime.hpp"
#include "uka/kv_offload.hpp"
#include "uka/mix_vram.hpp"
#include "uka/qwen4_kernels.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace uka;
using namespace uka::kernels;

namespace {

constexpr int NHEAD = 24;
constexpr int NKV = 2;
constexpr int HD = 256;
constexpr int NROT = 64;
constexpr int MAXSEQ = 128;
constexpr int POS = 95;
constexpr float EPS = 1e-6f;
constexpr float FREQ = 10000.0f;
constexpr float SCALE = 1.0f / 16.0f;

void chk(hipError_t st, const char* what) {
    if (st != hipSuccess) {
        std::fprintf(stderr, "FAIL %s: %s\n", what, hipGetErrorString(st));
        std::exit(2);
    }
}

int fail(const char* msg) {
    std::fprintf(stderr, "FAIL %s\n", msg);
    return 1;
}

int find_device(bool integrated, const char* arch_prefix) {
    int count = 0;
    chk(hipGetDeviceCount(&count), "hipGetDeviceCount");
    for (int i = 0; i < count; ++i) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, i) != hipSuccess) continue;
        const bool is_integrated = prop.integrated != 0 || std::string(prop.gcnArchName).find("gfx1151") != std::string::npos;
        if (is_integrated == integrated && std::string(prop.gcnArchName).find(arch_prefix) == 0) return i;
    }
    return -1;
}

bool same_bytes(const void* a, const void* b, size_t bytes, const char* name) {
    if (std::memcmp(a, b, bytes) == 0) {
        std::printf("PASS %s\n", name);
        return true;
    }
    size_t i = 0;
    const auto* pa = static_cast<const uint8_t*>(a);
    const auto* pb = static_cast<const uint8_t*>(b);
    while (i < bytes && pa[i] == pb[i]) ++i;
    std::fprintf(stderr, "FAIL %s: first diff byte %zu/%zu (0x%02x vs 0x%02x)\n",
                 name, i, bytes, pa[i], pb[i]);
    return false;
}

int placement_test() {
    Qwen4ExpConfig c;
    c.block_count = 40;
    c.embedding_length = 2048;
    c.head_count = 16;
    c.expert_used_count = 8;
    c.expert_ffn_length = 512;
    c.ssm_time_step_rank = 32;
    c.ssm_inner_size = 4096;
    c.ssm_group_count = 16;
    constexpr uint64_t weights = 28931077120ull + 806283520 + 684720128;
    const auto estimate = [&](uint64_t seq, uint64_t draft = 0) {
        return estimate_mix_vram(c, seq, weights, true, false, draft);
    };
    using Mode = OffloadMode;
    constexpr auto budget = kMixDefaultBudget;
    for (int k : {4, 16, 32, 64, 128, 256, 1024}) {
        const auto v = estimate(k * 1024);
        const auto p = place_mix(v, budget, true);
        if (p.kv != (k >= 128) || p.twx != (k == 1024) ||
            p.primary != v.base() + v.index + (p.kv ? 0 : v.kv) + (p.twx ? 0 : v.twx)) {
            std::fprintf(stderr, "placement %dK: local=%llu primary=%llu\n", k,
                         (unsigned long long)v.local(), (unsigned long long)p.primary);
            return 1;
        }
    }
    const auto v = estimate(65536);
    if (v.kv != 5 * kVramGiB / 4 || v.index != 40 * 1024 * 1024 ||
        v.twx != 100 * 1024 * 1024) return fail("FP16 KV / TWX bytes");
    if (place_mix(v, v.local(), true).kv || !place_mix(v, v.local()-1, true).kv ||
        place_mix(v, v.local()-v.kv, true).twx || !place_mix(v, v.local()-v.kv-1, true).twx)
        return fail("budget boundaries");
    if (place_mix(v, budget, false).kv || place_mix(v, budget, true, Mode::Local).kv ||
        !place_mix(estimate(4096), budget, true, Mode::Helper).kv ||
        !place_mix(estimate(131072), budget, true, Mode::Auto, Mode::Helper).twx ||
        place_mix(estimate(1048576), budget, true, Mode::Auto, Mode::Local).twx)
        return fail("helper and manual placement");
    const auto bundle = mix_route_bundle_bytes(c, 1024);
    constexpr uint64_t vocab = 248077;
    const uint64_t need = bundle + vocab * (768 + 4) + (160ull << 20);
    if (bundle < (393ull << 20) || !mix_route_bundle_fits(bundle, vocab, need, need + kVramGiB) ||
        mix_route_bundle_fits(bundle, vocab, need - 1, need + kVramGiB) ||
        mix_route_bundle_fits(bundle, vocab, need, need + kVramGiB - 1) ||
        !mix_route_bundle_fits(bundle, vocab, budget - estimate(8192).local(), 3 * kVramGiB) ||
        mix_route_bundle_fits(bundle, vocab, budget - v.local(), 3 * kVramGiB))
        return fail("local Twindex route budget");
    const auto draft = estimate(131072, kVramGiB / 2);
    if (draft.mtp != 3 * kVramGiB / 4 || !place_mix(draft, budget, true).kv ||
        place_mix(estimate(32768, kVramGiB / 2), budget, true).kv)
        return fail("MTP weights and private KV");
    if (mix_vram_budget(nullptr) != budget || mix_vram_budget("31.5") != 63*kVramGiB/2 ||
        mix_vram_budget("nan") || mix_vram_budget("0") || mix_vram_budget("30GiB"))
        return fail("budget parsing");
    return 0;
}

int self_test() {
    if (placement_test()) return 1;
    bool ok = true;
    static_assert(kv_extra_stage_bytes(4096, 2, 256, 16384) == 0);
    static_assert(kv_extra_stage_bytes(1048576, 2, 256, 16384) == (224ull << 20));
    static_assert(!kv_prefix_fits(0, 8) && !kv_prefix_fits(-1, 8));
    static_assert(kv_prefix_fits(8, 8) && !kv_prefix_fits(9, 8));
    static_assert(!kv_prefix_fits(kKvPrefetchRows + 1, 1048576));
    const auto small = make_kvoff_layout(NKV, MAXSEQ, HD, 16);
    ok &= kvoff_layout_disjoint(small);
    const auto large = make_kvoff_layout(2, 1048576, 256, 16);
    ok &= kvoff_layout_disjoint(large);
    ok &= large.committed_bytes == size_t(1073741824);
    ok &= large.total_bytes > 2 * large.committed_bytes;
    ok &= 10 * 2 * size_t(large.committed_bytes) == size_t(20) * 1024 * 1024 * 1024;
    unsetenv("UKA_KV_OFFLOAD_8060S");
    setenv("UKA_KV_OFFLOAD_HELPER", "1", 1);
    setenv("UKA_KV_OFFLOAD_8060S", "0", 1);
    ok &= !kv_offload_env_enabled();
    unsetenv("UKA_KV_OFFLOAD_8060S");
    ok &= kv_offload_env_enabled();
    setenv("UKA_KV_OFFLOAD_HELPER", "0", 1);
    ok &= !kv_offload_env_enabled();
    unsetenv("UKA_KV_OFFLOAD_HELPER");
    if (!ok) return fail("kvoff layout/self-test");
    std::printf("PASS kvoff layout self-test\n");
    return 0;
}

int gpu_test() {
    const int primary = find_device(false, "gfx1201");
    const int helper = find_device(true, "gfx1151");
    if (primary < 0 || helper < 0) return fail("requires gfx1201 primary and gfx1151 helper");
    std::printf("devices primary=%d helper=%d\n", primary, helper);

    std::mt19937 rng(42);
    auto rnd = [&]() { return std::uniform_real_distribution<float>(-1.0f, 1.0f)(rng); };
    std::vector<float> h_qfull(NHEAD * 2 * HD), h_kraw(NKV * HD), h_vraw(NKV * HD), h_knorm(HD);
    std::vector<__half> h_qfp16(NHEAD * HD);
    for (auto& x : h_qfull) x = rnd();
    for (auto& x : h_kraw) x = rnd();
    for (auto& x : h_vraw) x = rnd();
    for (auto& x : h_knorm) x = 1.0f + 0.1f * std::fabs(rnd());
    for (auto& x : h_qfp16) x = __float2half(0.25f * rnd());

    const auto layout = make_kvoff_layout(NKV, MAXSEQ, HD, 16);
    const size_t cache_elems = size_t(NKV) * MAXSEQ * HD;
    std::vector<__half> h_kinit(cache_elems), h_vinit(cache_elems);
    for (auto& x : h_kinit) x = __float2half(0.1f * rnd());
    for (auto& x : h_vinit) x = __float2half(0.1f * rnd());
    int32_t h_tiles[3] = {2, 0, 1};

    std::string err;
    SharedBuffer cache, exchange;
    if (!cache.alloc(layout.total_bytes, err)) return fail(("cache SharedBuffer: " + err).c_str());
    const size_t exchange_bytes = 1024 * 1024;
    if (!exchange.alloc(exchange_bytes, err)) return fail(("exchange SharedBuffer: " + err).c_str());
    auto* xb = static_cast<uint8_t*>(exchange.host_ptr);
    float* r_qfull = reinterpret_cast<float*>(xb);
    __half* r_qfp16 = reinterpret_cast<__half*>(xb + 64 * 1024);
    float* r_kraw = reinterpret_cast<float*>(xb + 96 * 1024);
    float* r_vraw = reinterpret_cast<float*>(xb + 128 * 1024);
    float* r_knorm = reinterpret_cast<float*>(xb + 160 * 1024);
    int32_t* r_tiles = reinterpret_cast<int32_t*>(xb + 192 * 1024);
    int32_t* r_pos = reinterpret_cast<int32_t*>(xb + 224 * 1024);
    float* r_out = reinterpret_cast<float*>(xb + 256 * 1024);

    auto* cb = static_cast<uint8_t*>(cache.host_ptr);
    __half* rk = reinterpret_cast<__half*>(cb + layout.k_offset);
    __half* rv = reinterpret_cast<__half*>(cb + layout.v_offset);
    __half* rks = reinterpret_cast<__half*>(cb + layout.k_scratch_offset);
    __half* rvs = reinterpret_cast<__half*>(cb + layout.v_scratch_offset);
    std::memcpy(rk, h_kinit.data(), cache_elems * sizeof(__half));
    std::memcpy(rv, h_vinit.data(), cache_elems * sizeof(__half));
    std::memcpy(r_knorm, h_knorm.data(), h_knorm.size() * sizeof(float));
    *r_pos = POS;

    chk(hipSetDevice(primary), "set primary");
    hipStream_t ps = nullptr, hs = nullptr;
    chk(hipStreamCreateWithFlags(&ps, hipStreamNonBlocking), "primary stream");
    chk(hipSetDevice(helper), "set helper");
    chk(hipStreamCreateWithFlags(&hs, hipStreamNonBlocking), "helper stream");
    chk(hipSetDevice(primary), "restore primary");

    float *d_qfull = nullptr, *d_kraw = nullptr, *d_vraw = nullptr, *d_knorm = nullptr, *d_out = nullptr;
    float *d_po = nullptr, *d_pm = nullptr, *d_pl = nullptr;
    __half *d_qfp16 = nullptr, *lk = nullptr, *lv = nullptr, *lk2 = nullptr, *lv2 = nullptr;
    int32_t *d_pos = nullptr, *d_tiles = nullptr;
    const size_t qfull_bytes = h_qfull.size() * sizeof(float);
    const size_t qfp16_bytes = h_qfp16.size() * sizeof(__half);
    const size_t raw_bytes = h_kraw.size() * sizeof(float);
    const size_t out_bytes = size_t(NHEAD) * HD * sizeof(float);
    const size_t cache_bytes = cache_elems * sizeof(__half);
    chk(hipMalloc(&d_qfull, qfull_bytes), "malloc d_qfull");
    chk(hipMalloc(&d_qfp16, qfp16_bytes), "malloc d_qfp16");
    chk(hipMalloc(&d_kraw, raw_bytes), "malloc d_kraw");
    chk(hipMalloc(&d_vraw, raw_bytes), "malloc d_vraw");
    chk(hipMalloc(&d_knorm, h_knorm.size() * sizeof(float)), "malloc d_knorm");
    chk(hipMalloc(&d_pos, sizeof(int32_t)), "malloc d_pos");
    chk(hipMalloc(&d_tiles, sizeof(h_tiles)), "malloc d_tiles");
    chk(hipMalloc(&lk, cache_bytes), "malloc lk");
    chk(hipMalloc(&lv, cache_bytes), "malloc lv");
    chk(hipMalloc(&lk2, cache_bytes), "malloc lk2");
    chk(hipMalloc(&lv2, cache_bytes), "malloc lv2");
    chk(hipMalloc(&d_po, size_t(kQsaDecodeSplits) * NHEAD * HD * sizeof(float)), "malloc part o");
    chk(hipMalloc(&d_pm, size_t(kQsaDecodeSplits) * NHEAD * sizeof(float)), "malloc part m");
    chk(hipMalloc(&d_pl, size_t(kQsaDecodeSplits) * NHEAD * sizeof(float)), "malloc part l");
    chk(hipMalloc(&d_out, out_bytes), "malloc out");
    chk(hipMemcpy(d_qfull, h_qfull.data(), qfull_bytes, hipMemcpyHostToDevice), "copy qfull");
    chk(hipMemcpy(d_qfp16, h_qfp16.data(), qfp16_bytes, hipMemcpyHostToDevice), "copy qfp16");
    chk(hipMemcpy(d_kraw, h_kraw.data(), raw_bytes, hipMemcpyHostToDevice), "copy kraw");
    chk(hipMemcpy(d_vraw, h_vraw.data(), raw_bytes, hipMemcpyHostToDevice), "copy vraw");
    chk(hipMemcpy(d_knorm, h_knorm.data(), h_knorm.size() * sizeof(float), hipMemcpyHostToDevice), "copy knorm");
    chk(hipMemcpy(d_pos, r_pos, sizeof(int32_t), hipMemcpyHostToDevice), "copy pos");
    chk(hipMemcpy(d_tiles, h_tiles, sizeof(h_tiles), hipMemcpyHostToDevice), "copy tiles");
    chk(hipMemcpy(lk, h_kinit.data(), cache_bytes, hipMemcpyHostToDevice), "copy lk");
    chk(hipMemcpy(lv, h_vinit.data(), cache_bytes, hipMemcpyHostToDevice), "copy lv");
    chk(hipMemcpy(lk2, h_kinit.data(), cache_bytes, hipMemcpyHostToDevice), "copy lk2");
    chk(hipMemcpy(lv2, h_vinit.data(), cache_bytes, hipMemcpyHostToDevice), "copy lv2");

    // Local gfx1201 reference: ordinary device memory end-to-end.
    launch_qsa_k_norm_rope_append(d_kraw, d_vraw, d_knorm, lk, lv,
                                  NKV, HD, NROT, d_pos, MAXSEQ, FREQ, EPS, ps);
    launch_qsa_decode_attn_gated_sparse(d_qfp16, d_qfull, lk, lv, d_po, d_pm, d_pl, d_out,
                                        NHEAD, NKV, HD, d_pos, MAXSEQ, SCALE, ps,
                                        d_tiles, 3, -1);

    // Offload-shaped path: D2H copies on gfx1201 publish through a cross-device
    // event, then gfx1151 consumes the coherent pinned payloads and UMA cache.
    chk(hipMemcpyAsync(r_qfull, d_qfull, qfull_bytes, hipMemcpyDeviceToHost, ps), "stage qfull");
    chk(hipMemcpyAsync(r_qfp16, d_qfp16, qfp16_bytes, hipMemcpyDeviceToHost, ps), "stage qfp16");
    chk(hipMemcpyAsync(r_kraw, d_kraw, raw_bytes, hipMemcpyDeviceToHost, ps), "stage kraw");
    chk(hipMemcpyAsync(r_vraw, d_vraw, raw_bytes, hipMemcpyDeviceToHost, ps), "stage vraw");
    chk(hipMemcpyAsync(r_tiles, d_tiles, sizeof(h_tiles), hipMemcpyDeviceToHost, ps), "stage tiles");
    hipEvent_t ev_in = nullptr, ev_out = nullptr;
    chk(hipEventCreateWithFlags(&ev_in, hipEventDisableTiming | hipEventReleaseToSystem), "event in");
    chk(hipEventRecord(ev_in, ps), "record input");
    chk(hipSetDevice(helper), "set helper launch");
    chk(hipEventCreateWithFlags(&ev_out, hipEventDisableTiming | hipEventReleaseToSystem), "event out");
    chk(hipStreamWaitEvent(hs, ev_in, 0), "helper wait input");
    float* h_po = nullptr;
    float* h_pm = nullptr;
    float* h_pl = nullptr;
    chk(hipMalloc(&h_po, size_t(kQsaDecodeSplits) * NHEAD * HD * sizeof(float)), "helper part o");
    chk(hipMalloc(&h_pm, size_t(kQsaDecodeSplits) * NHEAD * sizeof(float)), "helper part m");
    chk(hipMalloc(&h_pl, size_t(kQsaDecodeSplits) * NHEAD * sizeof(float)), "helper part l");
    launch_qsa_k_norm_rope_append(r_kraw, r_vraw, r_knorm, rk, rv,
                                  NKV, HD, NROT, r_pos, MAXSEQ, FREQ, EPS, hs);
    launch_qsa_decode_attn_gated_sparse(r_qfp16, r_qfull, rk, rv, h_po, h_pm, h_pl, r_out,
                                        NHEAD, NKV, HD, r_pos, MAXSEQ, SCALE, hs,
                                        r_tiles, 3, -1);
    chk(hipGetLastError(), "helper offload launches");
    chk(hipEventRecord(ev_out, hs), "record output");
    chk(hipSetDevice(primary), "restore primary wait");
    chk(hipStreamWaitEvent(ps, ev_out, 0), "primary wait output");
    chk(hipStreamSynchronize(ps), "sync primary");
    chk(hipSetDevice(helper), "set helper sync");
    chk(hipStreamSynchronize(hs), "sync helper");
    chk(hipSetDevice(primary), "restore primary compare");

    bool ok = true;
    std::vector<__half> h_lk(cache_elems), h_lv(cache_elems);
    std::vector<float> h_lout(NHEAD * HD);
    chk(hipMemcpy(h_lk.data(), lk, cache_bytes, hipMemcpyDeviceToHost), "read local k");
    chk(hipMemcpy(h_lv.data(), lv, cache_bytes, hipMemcpyDeviceToHost), "read local v");
    chk(hipMemcpy(h_lout.data(), d_out, out_bytes, hipMemcpyDeviceToHost), "read local out");
    ok &= same_bytes(h_lk.data(), rk, cache_bytes, "remote append K bitexact");
    ok &= same_bytes(h_lv.data(), rv, cache_bytes, "remote append V bitexact");
    if (!same_bytes(h_lout.data(), r_out, out_bytes, "remote sparse attention bitexact")) {
        double max_abs = 0.0;
        for (size_t i = 0; i < h_lout.size(); ++i)
            max_abs = std::max(max_abs, std::abs(double(h_lout[i]) - double(r_out[i])));
        std::fprintf(stderr, "attention max abs diff %.9g\n", max_abs);
        ok = false;
    }

    // Speculative scratch: write logical row 77 at physical scratch slot 2,
    // commit only that accepted row, and compare it with a direct committed
    // append while rows 76/78 remain byte-identical to the initial cache.
    const int32_t rope_pos = 77, scratch_slot = 2;
    *r_pos = rope_pos;
    int32_t* r_scratch_pos = r_pos + 1;
    *r_scratch_pos = scratch_slot;
    chk(hipSetDevice(helper), "set helper scratch");
    launch_qsa_k_norm_rope_append_slot(r_kraw, r_vraw, r_knorm, rks, rvs,
                                       NKV, HD, NROT, r_pos, r_scratch_pos,
                                       layout.scratch_slots, FREQ, EPS, hs);
    launch_qsa_kv_commit_rows(rks, rvs, rk, rv, scratch_slot, rope_pos, 1,
                              NKV, HD, layout.scratch_slots, MAXSEQ, hs);
    chk(hipStreamSynchronize(hs), "sync scratch helper");
    chk(hipSetDevice(primary), "set primary scratch ref");
    chk(hipMemcpy(d_pos, &rope_pos, sizeof(rope_pos), hipMemcpyHostToDevice), "copy scratch rope pos");
    launch_qsa_k_norm_rope_append(d_kraw, d_vraw, d_knorm, lk2, lv2,
                                  NKV, HD, NROT, d_pos, MAXSEQ, FREQ, EPS, ps);
    chk(hipStreamSynchronize(ps), "sync scratch ref");
    const size_t row_stride = size_t(MAXSEQ) * HD;
    const size_t row_bytes = size_t(HD) * sizeof(__half);
    std::vector<__half> refrow(NKV * HD), rr(NKV * HD);
    for (int h = 0; h < NKV; ++h) {
        chk(hipMemcpy(refrow.data() + h * HD, lk2 + h * row_stride + rope_pos * HD,
                      row_bytes, hipMemcpyDeviceToHost), "read scratch ref K");
        std::memcpy(rr.data() + h * HD, rk + h * row_stride + rope_pos * HD, row_bytes);
    }
    ok &= same_bytes(refrow.data(), rr.data(), refrow.size() * sizeof(__half), "scratch committed K row bitexact");
    for (int h = 0; h < NKV; ++h) {
        chk(hipMemcpy(refrow.data() + h * HD, lv2 + h * row_stride + rope_pos * HD,
                      row_bytes, hipMemcpyDeviceToHost), "read scratch ref V");
        std::memcpy(rr.data() + h * HD, rv + h * row_stride + rope_pos * HD, row_bytes);
    }
    ok &= same_bytes(refrow.data(), rr.data(), refrow.size() * sizeof(__half), "scratch committed V row bitexact");
    for (int pos : {rope_pos - 1, rope_pos + 1}) {
        for (int h = 0; h < NKV; ++h) {
            ok &= std::memcmp(rk + h * row_stride + pos * HD,
                              h_kinit.data() + h * row_stride + pos * HD, row_bytes) == 0;
            ok &= std::memcmp(rv + h * row_stride + pos * HD,
                              h_vinit.data() + h * row_stride + pos * HD, row_bytes) == 0;
        }
    }
    if (ok) std::printf("PASS scratch neighbor rows unpolluted\n");
    else std::fprintf(stderr, "FAIL scratch neighbor rows unpolluted\n");

    hipSetDevice(helper);
    hipFree(h_po); hipFree(h_pm); hipFree(h_pl);
    hipEventDestroy(ev_out);
    hipStreamDestroy(hs);
    hipSetDevice(primary);
    hipEventDestroy(ev_in);
    hipStreamDestroy(ps);
    hipFree(d_qfull); hipFree(d_qfp16); hipFree(d_kraw); hipFree(d_vraw); hipFree(d_knorm);
    hipFree(d_pos); hipFree(d_tiles); hipFree(lk); hipFree(lv); hipFree(lk2); hipFree(lv2);
    hipFree(d_po); hipFree(d_pm); hipFree(d_pl); hipFree(d_out);
    if (!ok) return 1;
    std::printf("PASS kvoff gpu-smoke\n");
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--self-test") == 0) return self_test();
    if (argc > 1 && std::strcmp(argv[1], "--gpu") == 0) return gpu_test();
    std::fprintf(stderr, "usage: %s --self-test|--gpu\n", argv[0]);
    return 2;
}
