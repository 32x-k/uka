// EXL3 Trellis GEMV roofline microbench (standalone, measurement only).
//
// Times the real decode kernels on real checkpoint matrices at M=1 (decode)
// and M=8 (tree-verify batch):
//   dense projections : launch_exl3_gemv_f16 (M=1) / launch_exl3_gemm_wmma (M=8)
//   MoE experts       : launch_exl3_moe_gate_up_swiglu + launch_exl3_moe_down_weighted
//                       (M=1, 10 hot experts) and the grouped verify variants
//                       (M=8: 10 groups x 8 pairs)
//   lm_head           : launch_exl3_lmhead_argmax (M=1, M=8)
//
// Per measurement: ms/iter (>=500 iterations), weight-stream GB/s
// (trellis+suh+svh bytes actually read), equivalent Mweights/s
// (rows*cols*m / time), and an L2-resident-input variant:
//   * VMM alias   : same kernel + same grid, full trellis VA range backed by a
//                   single small physical allocation (all reads hit L2).
//                   Time ~= unchanged -> ALU-bound; much faster -> memory-bound.
//   * reduced-N   : fallback when hipMemMap is unavailable: same kernel, same
//                   cols, rows shrunk so trellis fits L2. Compare per-tile
//                   time against the full shape.
//
// Usage: uka-exl3-roofline <exl3_model_dir> [--no-l2] [--iters N]
// Weight bytes counted = trellis_bytes + 2*(cols+rows) (suh+svh fp16).
// Run under rocprofv3 --kernel-trace for per-kernel counters.

#include "uka/exl3.hpp"
#include "uka/lmhead_fused.hpp"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int kWarmup = 50;
int g_iters = 600;

double now_ms() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

struct DevMat {
    uka::Exl3Matrix m{};   // device-pointer copy
    void* buf = nullptr;   // contiguous device allocation (trellis|suh|svh)
    size_t weight_bytes = 0;
};

bool upload_mat(const uka::Exl3Matrix& h, DevMat& d) {
    d.weight_bytes = h.trellis_bytes + 2 * size_t(h.cols + h.rows);
    if (hipMalloc(&d.buf, d.weight_bytes) != hipSuccess) return false;
    uint8_t* p = static_cast<uint8_t*>(d.buf);
    hipMemcpy(p, h.trellis, h.trellis_bytes, hipMemcpyHostToDevice);
    p += h.trellis_bytes;
    hipMemcpy(p, h.suh, 2 * h.cols, hipMemcpyHostToDevice); p += 2 * h.cols;
    hipMemcpy(p, h.svh, 2 * h.rows, hipMemcpyHostToDevice); p += 2 * h.rows;
    d.m = h;
    uint8_t* q = static_cast<uint8_t*>(d.buf);
    d.m.trellis = q; q += h.trellis_bytes;
    d.m.suh = q; q += 2 * h.cols;
    d.m.svh = q;
    return hipGetLastError() == hipSuccess;
}

// ---- VMM aliasing: one small physical allocation under the whole VA range --
struct AliasBuf {
    void* va = nullptr;
    size_t bytes = 0;
    bool ok = false;
};

bool alloc_alias(size_t virt_bytes, int dev, AliasBuf& out) {
    size_t gran = 0;
    hipMemAllocationProp prop{};
    prop.type = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = dev;
    if (hipMemGetAllocationGranularity(&gran, &prop,
                                       hipMemAllocationGranularityMinimum) != hipSuccess)
        return false;
    const size_t phys = 2ull << 20; // 2 MiB of real storage behind the alias
    const size_t chunk = phys > gran ? phys : gran;
    hipMemGenericAllocationHandle_t h;
    if (hipMemCreate(&h, phys, &prop, 0) != hipSuccess) return false;
    void* va = nullptr;
    if (hipMemAddressReserve(&va, virt_bytes, gran, 0, 0) != hipSuccess) {
        hipMemRelease(h);
        return false;
    }
    for (size_t off = 0; off < virt_bytes; off += chunk) {
        const size_t n = (virt_bytes - off < chunk) ? virt_bytes - off : chunk;
        if (hipMemMap(static_cast<uint8_t*>(va) + off, n, 0, h, 0) != hipSuccess) {
            hipMemUnmap(va, virt_bytes);
            hipMemAddressFree(va, virt_bytes);
            hipMemRelease(h);
            return false;
        }
    }
    hipMemAccessDesc ad{};
    ad.location.type = hipMemLocationTypeDevice;
    ad.location.id = dev;
    ad.flags = hipMemAccessFlagsProtReadWrite;
    if (hipMemSetAccess(va, virt_bytes, &ad, 1) != hipSuccess) {
        hipMemUnmap(va, virt_bytes);
        hipMemAddressFree(va, virt_bytes);
        hipMemRelease(h);
        return false;
    }
    out.va = va; out.bytes = virt_bytes; out.ok = true;
    return true;
}

struct Timer {
    hipStream_t s = nullptr;
    template <typename F> double time(F&& f, int iters) {
        for (int i = 0; i < kWarmup; ++i) f();
        hipStreamSynchronize(s);
        const double t0 = now_ms();
        for (int i = 0; i < iters; ++i) f();
        hipStreamSynchronize(s);
        return (now_ms() - t0) / iters;
    }
};

void report(const char* shape, const char* kernel, int m, double ms,
            size_t weight_bytes, int rows, int cols, const char* note = "") {
    const double gbps = weight_bytes / (ms * 1e6);           // bytes/1e9 per s
    const double mwps = double(rows) * cols * m / (ms * 1e3); // weights/1e6 per s
    std::printf("%-34s %-26s m=%d  %8.3f ms | %7.1f GB/s | %8.1f Mw/s %s\n",
                shape, kernel, m, ms, gbps, mwps, note);
    std::fflush(stdout);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <exl3_model_dir> [--no-l2] [--iters N]\n", argv[0]);
        return 1;
    }
    const std::string dir = argv[1];
    bool do_l2 = true;
    for (int i = 2; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--no-l2")) do_l2 = false;
        if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) g_iters = std::atoi(argv[++i]);
    }

    // Pick the gfx1201 device (R9700). Single-GPU jobs see only one device.
    int dev = 0, ndev = 0;
    hipGetDeviceCount(&ndev);
    for (int i = 0; i < ndev; ++i) {
        hipDeviceProp_t p{};
        hipGetDeviceProperties(&p, i);
        std::fprintf(stderr, "[roofline] dev %d: %s %s\n", i, p.name, p.gcnArchName);
        if (std::strstr(p.gcnArchName, "gfx1201")) dev = i;
    }
    hipSetDevice(dev);
    hipDeviceProp_t dp{};
    hipGetDeviceProperties(&dp, dev);
    std::fprintf(stderr, "[roofline] using dev %d: %s (%s, L2=%zu KiB, %d CUs)\n",
                 dev, dp.name, dp.gcnArchName, size_t(dp.l2CacheSize) / 1024, dp.multiProcessorCount);

    uka::Exl3Checkpoint ckpt;
    std::string err;
    if (!ckpt.open(dir, err)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 1; }

    hipStream_t s = nullptr;
    hipStreamCreate(&s);
    Timer T{s};

    auto get = [&](const char* prefix, DevMat& d) {
        uka::Exl3Matrix h;
        if (!ckpt.matrix(prefix, h, err)) {
            std::fprintf(stderr, "matrix %s: %s\n", prefix, err.c_str());
            std::exit(1);
        }
        if (!upload_mat(h, d)) { std::fprintf(stderr, "upload %s failed\n", prefix); std::exit(1); }
    };

    // Scratch + io buffers sized for the largest shapes.
    _Float16 *x = nullptr, *xr = nullptr;
    float* y = nullptr;
    int32_t* ids = nullptr;
    hipMalloc(&x, 8 * 2560 * sizeof(_Float16));
    hipMalloc(&xr, 8 * 2560 * sizeof(_Float16));
    hipMalloc(&y, 8 * 248320 * sizeof(float));
    hipMalloc(&ids, 64 * sizeof(int32_t));
    hipMemset(x, 0x3c, 8 * 2560 * sizeof(_Float16));

    // ---- dense projections -------------------------------------------------
    struct Dense { const char* name; const char* prefix; };
    const char* LB = "model.language_model.layers.";
    std::vector<Dense> dense = {
        {"attn.q_proj 12288x2560",   nullptr},
        {"attn.o_proj 2560x6144",    nullptr},
        {"linear.in_proj_qkv 10240x2560", nullptr},
        {"linear.out_proj 2560x6144", nullptr},
        {"shared.gate 640x2560",     nullptr},
        {"shared.down 2560x640",     nullptr},
        {"lm_head 248320x2560",      nullptr},
    };
    std::vector<std::string> pfx = {
        std::string(LB) + "3.self_attn.q_proj",
        std::string(LB) + "3.self_attn.o_proj",
        std::string(LB) + "0.linear_attn.in_proj_qkv",
        std::string(LB) + "0.linear_attn.out_proj",
        std::string(LB) + "0.mlp.shared_expert.gate_proj",
        std::string(LB) + "0.mlp.shared_expert.down_proj",
        "lm_head",
    };
    for (size_t i = 0; i < dense.size(); ++i) dense[i].prefix = pfx[i].c_str();

    std::printf("\n== dense projections (gemv_f16 M=1, gemm_wmma M=8) ==\n");
    std::vector<DevMat> dm(dense.size());
    for (size_t i = 0; i < dense.size(); ++i) {
        get(dense[i].prefix, dm[i]);
        double ms1 = T.time([&] {
            uka::launch_exl3_gemv_f16(dm[i].m, x, y, xr, 1, s);
        }, g_iters);
        report(dense[i].name, "gemv_f16", 1, ms1, dm[i].weight_bytes,
               dm[i].m.rows, dm[i].m.cols);
        double ms8 = T.time([&] {
            uka::launch_exl3_gemm_wmma(dm[i].m, x, y, xr, 8, s);
        }, g_iters);
        report(dense[i].name, "gemm_wmma", 8, ms8, dm[i].weight_bytes,
               dm[i].m.rows, dm[i].m.cols);
    }

    // lm_head fused argmax (the kernel decode actually runs).
    std::printf("\n== lm_head fused argmax ==\n");
    {
        double ms1 = T.time([&] {
            uka::launch_exl3_lmhead_argmax(dm[6].m, x, 1, nullptr, 0.f,
                                           nullptr, 1.0f, ids, s);
        }, g_iters);
        report("lm_head 248320x2560", "lmhead_argmax", 1, ms1,
               dm[6].weight_bytes, dm[6].m.rows, dm[6].m.cols);
        double ms8 = T.time([&] {
            uka::launch_exl3_lmhead_argmax(dm[6].m, x, 8, nullptr, 0.f,
                                           nullptr, 1.0f, ids, s);
        }, g_iters);
        report("lm_head 248320x2560", "lmhead_argmax", 8, ms8,
               dm[6].weight_bytes, dm[6].m.rows, dm[6].m.cols);
    }

    // ---- MoE experts (10 real experts, decode path) -------------------------
    std::printf("\n== MoE experts (10 hot experts/token) ==\n");
    {
        uka::Exl3Expert hexp[10];
        uka::Exl3Expert* dexp = nullptr;
        uka::Exl3Expert host[10];
        const std::string ebase = std::string(LB) + "0.mlp.experts.";
        for (int e = 0; e < 10; ++e) {
            DevMat g, u, d;
            get((ebase + std::to_string(e) + ".gate_proj").c_str(), g);
            get((ebase + std::to_string(e) + ".up_proj").c_str(), u);
            get((ebase + std::to_string(e) + ".down_proj").c_str(), d);
            host[e].gate = g.m; host[e].up = u.m; host[e].down = d.m;
            hexp[e] = host[e];
        }
        hipMalloc(&dexp, sizeof(host));
        hipMemcpy(dexp, host, sizeof(host), hipMemcpyHostToDevice);
        _Float16* moe_scr = nullptr;
        hipMalloc(&moe_scr, 10 * 640 * sizeof(_Float16));
        float* router = nullptr;
        hipMalloc(&router, 10 * sizeof(float));
        float* moe_y = nullptr;
        hipMalloc(&moe_y, 8 * 2560 * sizeof(float));

        const size_t exp_bytes = 2 * (640ull * 2560 / 16 * 4 + 2 * (2560 + 640)) +
                                 (2560ull * 640 / 16 * 4 + 2 * (640 + 2560));
        double ms_gu = T.time([&] {
            uka::launch_exl3_moe_gate_up_swiglu(dexp, 10, 640, x, moe_scr, s);
        }, g_iters);
        report("moe.gate_up x10 640x2560", "moe_gate_up_swiglu", 1, ms_gu,
               10 * (exp_bytes * 2 / 3), 640, 2560);
        double ms_dn = T.time([&] {
            uka::launch_exl3_moe_down_weighted(dexp, 10, 2560, moe_scr, router, moe_y, s);
        }, g_iters);
        report("moe.down x10 2560x640", "moe_down_weighted", 1, ms_dn,
               10 * (exp_bytes / 3), 2560, 640);

        // M=8 grouped verify: 10 groups (one per expert) x 8 pairs.
        int32_t h_off[11], h_tok[80], h_grp[80], h_sgu[10], h_sdn[10], h_tp[80];
        float h_rw[80];
        for (int g = 0; g < 10; ++g) {
            h_off[g] = 8 * g; h_sgu[g] = 1; h_sdn[g] = 1;
            for (int r = 0; r < 8; ++r) {
                h_tok[8 * g + r] = r; h_grp[8 * g + r] = g; h_rw[8 * g + r] = 0.1f;
                h_tp[r * 10 + g] = 8 * g + r;
            }
        }
        h_off[10] = 80;
        int32_t *d_off, *d_tok, *d_grp, *d_sgu, *d_sdn, *d_tp;
        float* d_rw;
        hipMalloc(&d_off, sizeof(h_off)); hipMalloc(&d_tok, sizeof(h_tok));
        hipMalloc(&d_grp, sizeof(h_grp)); hipMalloc(&d_sgu, sizeof(h_sgu));
        hipMalloc(&d_sdn, sizeof(h_sdn)); hipMalloc(&d_tp, sizeof(h_tp));
        hipMalloc(&d_rw, sizeof(h_rw));
        hipMemcpy(d_off, h_off, sizeof(h_off), hipMemcpyHostToDevice);
        hipMemcpy(d_tok, h_tok, sizeof(h_tok), hipMemcpyHostToDevice);
        hipMemcpy(d_grp, h_grp, sizeof(h_grp), hipMemcpyHostToDevice);
        hipMemcpy(d_sgu, h_sgu, sizeof(h_sgu), hipMemcpyHostToDevice);
        hipMemcpy(d_sdn, h_sdn, sizeof(h_sdn), hipMemcpyHostToDevice);
        hipMemcpy(d_tp, h_tp, sizeof(h_tp), hipMemcpyHostToDevice);
        hipMemcpy(d_rw, h_rw, sizeof(h_rw), hipMemcpyHostToDevice);
        _Float16* gscr = nullptr;
        hipMalloc(&gscr, 80 * 640 * sizeof(_Float16));

        double ms_g8 = T.time([&] {
            uka::launch_exl3_moe_grouped_gate_up_swiglu(
                dexp, d_off, d_tok, d_grp, d_sgu, 10, 80, 1, 640, x, gscr, s, 8);
        }, g_iters);
        report("moe.gate_up grp10x8", "grouped_gate_up", 8, ms_g8,
               10 * (exp_bytes * 2 / 3), 640, 2560);
        double ms_d8 = T.time([&] {
            uka::launch_exl3_moe_grouped_down_weighted(
                dexp, d_off, d_grp, d_sdn, 10, 80, 1, 2560, gscr, d_tp, d_rw,
                8, 10, moe_y, s);
        }, g_iters);
        report("moe.down grp10x8", "grouped_down", 8, ms_d8,
               10 * (exp_bytes / 3), 2560, 640);
    }

    // ---- L2-resident variants ------------------------------------------------
    if (do_l2) {
        std::printf("\n== L2-resident weight variants ==\n");
        // (a) VMM-aliased full-shape weights (same kernel, same grid).
        for (size_t i = 0; i < dense.size(); ++i) {
            AliasBuf ab{};
            uka::Exl3Matrix am = dm[i].m;
            if (!alloc_alias(dm[i].m.trellis_bytes, dev, ab)) {
                std::printf("%-34s VMM alias unsupported — skipped\n", dense[i].name);
                continue;
            }
            am.trellis = ab.va;
            double ms1 = T.time([&] {
                uka::launch_exl3_gemv_f16(am, x, y, xr, 1, s);
            }, g_iters);
            report(dense[i].name, "gemv_f16 L2alias", 1, ms1,
                   dm[i].weight_bytes, dm[i].m.rows, dm[i].m.cols);
            double ms8 = T.time([&] {
                uka::launch_exl3_gemm_wmma(am, x, y, xr, 8, s);
            }, g_iters);
            report(dense[i].name, "gemm_wmma L2alias", 8, ms8,
                   dm[i].weight_bytes, dm[i].m.rows, dm[i].m.cols);
        }
        // (b) reduced-N real-garbage matrices (always works): same kernel +
        // cols, rows cut so trellis <= ~2 MiB.
        for (size_t i = 0; i < dense.size(); ++i) {
            uka::Exl3Matrix sm = dm[i].m;
            const int max_rows = int((2ull << 20) * 16 / sm.cols / sm.bits_x2()) * 16;
            sm.rows = std::min(dm[i].m.rows, std::max(max_rows, 128));
            if (sm.rows == dm[i].m.rows) continue; // already tiny
            sm.trellis_bytes = size_t(sm.rows) * sm.cols / 16 * sm.bits_x2();
            void* tb; hipMalloc(&tb, sm.trellis_bytes);
            void* su; hipMalloc(&su, 2 * sm.cols); hipMemset(su, 0x3c, 2 * sm.cols);
            void* sv; hipMalloc(&sv, 2 * sm.rows); hipMemset(sv, 0x3c, 2 * sm.rows);
            sm.trellis = tb; sm.suh = su; sm.svh = sv;
            const size_t wb = sm.trellis_bytes + 2 * size_t(sm.cols + sm.rows);
            double ms1 = T.time([&] {
                uka::launch_exl3_gemv_f16(sm, x, y, xr, 1, s);
            }, g_iters);
            report(dense[i].name, "gemv_f16 L2fit", 1, ms1, wb, sm.rows, sm.cols,
                   "(reduced N)");
        }
    }
    std::printf("\nDONE\n");
    return 0;
}
