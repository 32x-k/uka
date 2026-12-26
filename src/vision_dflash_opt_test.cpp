// CPU-only test for:
//   1. VisionEncoder on-demand residency state machine (UKA_VISION_ONDEMAND):
//      Unloaded -> Configured -> Resident -> Configured(released) -> Resident
//      (reloaded) -> Unloaded, with idempotent release and safe failures.
//   2. DFlash2 Context-KV sliding-window planners: only the last 2048 positions
//      of a prompt may ever be captured/committed; incremental commits dedup
//      already-committed positions via a contiguous high-water mark.
// No GPU is touched: every exercised path stops before the first HIP call.
#include "uka/vision.hpp"
#include "uka/dflash2.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace uka {
// Friend seam declared in vision.hpp: lets the test simulate GPU residency
// without performing any HIP allocation.
struct VisionEncoderTestAccess {
    static void mark_resident(VisionEncoder& v) { v.resident_ = true; }
    static size_t vram_allocs(const VisionEncoder& v) { return v.vram_allocs_.size(); }
};
} // namespace uka

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool ok, const char* description) {
    if (ok) {
        ++g_pass;
        std::fprintf(stderr, "  PASS: %s\n", description);
    } else {
        ++g_fail;
        std::fprintf(stderr, "  FAIL: %s\n", description);
    }
}

using uka::VisionEncoder;
using Residency = VisionEncoder::Residency;
using uka::VisionEncoderTestAccess;

std::string write_dummy_gguf() {
    // A file that passes the cheap "GGUF" magic sniff in on-demand load() but
    // fails the real parser inside ensure_gpu_loaded()/load_weights_().
    std::string path = "./vision_dflash_opt_test_dummy.gguf";
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    const char magic[] = {'G', 'G', 'U', 'F', 0, 0, 0, 0};
    f.write(magic, sizeof(magic));
    f.close();
    return path;
}

void test_vision_ondemand() {
    std::fprintf(stderr, "[1] VisionEncoder on-demand state machine\n");
    const std::string dummy = write_dummy_gguf();
    std::string err;

    // --- Fresh encoder: Unloaded ---
    {
        VisionEncoder v;
        check(v.residency() == Residency::Unloaded, "fresh encoder is Unloaded");
        check(!v.is_loaded() && !v.gpu_resident(), "fresh encoder reports not loaded/resident");

        // Safe failures before any configuration
        std::vector<float> out;
        int ntok = 0;
        check(!v.encode_image_file("x.ppm", out, ntok, nullptr, err) && !err.empty(),
              "encode_image_file on Unloaded fails safely");
        err.clear();
        check(!v.encode_image_bytes(reinterpret_cast<const uint8_t*>("P6"), 2, out, ntok, nullptr, err) && !err.empty(),
              "encode_image_bytes on Unloaded fails safely");
        v.release_gpu(); // must be a harmless no-op
        check(v.residency() == Residency::Unloaded, "release_gpu on Unloaded is a no-op");

        v.set_ondemand(false);
        // Eager load of a missing file must fail the same way as before.
        err.clear();
        check(!v.load("/definitely/missing/mmproj.gguf", 0, err) && !err.empty(),
              "eager load of missing mmproj fails");
        check(v.residency() == Residency::Unloaded, "failed load leaves encoder Unloaded");
    }

    // --- On-demand via UKA_VISION_ONDEMAND=1 ---
    setenv("UKA_VISION_ONDEMAND", "1", 1);
    {
        VisionEncoder v;
        err.clear();
        check(v.load(dummy, 0, err), "on-demand load succeeds without touching the GPU");
        check(v.residency() == Residency::Configured, "on-demand load lands in Configured");
        check(v.is_loaded(), "Configured encoder accepts vision requests (is_loaded)");
        check(!v.gpu_resident() && VisionEncoderTestAccess::vram_allocs(v) == 0,
              "Configured encoder holds 0 VRAM allocations");
        check(v.ondemand(), "ondemand flag latched from env");

        // ensure_gpu_loaded on a bogus GGUF must fail safely and stay Configured.
        err.clear();
        check(!v.ensure_gpu_loaded(err) && !err.empty(),
              "ensure_gpu_loaded fails cleanly on corrupt mmproj");
        check(!v.gpu_resident() && v.residency() == Residency::Configured,
              "failed ensure keeps Configured state (retryable)");

        // A missing image must leave the encoder configured.
        std::vector<float> out;
        int ntok = 0;
        err.clear();
        check(!v.encode_image_file("x.ppm", out, ntok, nullptr, err),
              "missing image fails safely");
        err.clear();
        check(!v.encode_image_bytes(reinterpret_cast<const uint8_t*>("P6"), 2, out, ntok, nullptr, err) &&
              err == "Invalid PPM image", "reject malformed PPM before weight expansion");
        check(v.residency() == Residency::Configured, "failed encode returns to Configured");

        // Simulated residency: Resident -> release -> Configured -> reload -> Resident.
        VisionEncoderTestAccess::mark_resident(v);
        check(v.gpu_resident() && v.residency() == Residency::Resident, "marked resident");
        v.release_gpu();
        check(!v.gpu_resident() && v.residency() == Residency::Configured,
              "release_gpu drops back to Configured");
        v.release_gpu();
        check(v.residency() == Residency::Configured, "double release_gpu is guarded");
        VisionEncoderTestAccess::mark_resident(v); // reload
        check(v.gpu_resident(), "reload reaches Resident again");
        v.release_gpu();
        v.release_gpu();
        check(!v.gpu_resident(), "release after reload is clean");

        v.unload();
        check(v.residency() == Residency::Unloaded && !v.is_loaded(),
              "unload returns to Unloaded");
    }
    unsetenv("UKA_VISION_ONDEMAND");

    // --- Default on-demand mode (no env) ---
    {
        VisionEncoder v;
        // Default mode must never expand weights on a text-only request.
        err.clear();
        check(v.load(dummy, 0, err) && v.residency() == Residency::Configured,
              "default mode defers GPU expansion without env");
        v.unload();
    }

    // --- Eager mode still fails on a corrupt file, Unloaded afterwards ---
    {
        VisionEncoder v;
        v.set_ondemand(false);
        err.clear();
        check(!v.load(dummy, 0, err), "eager load of corrupt mmproj fails");
        check(v.residency() == Residency::Unloaded, "eager failure leaves Unloaded");
    }

    std::remove(dummy.c_str());
}

// ---------------------------------------------------------------------------
// DFlash2 Context-KV window planners
// ---------------------------------------------------------------------------

using uka::DFlash2Drafter;
constexpr int W = DFlash2Drafter::kSlidingWindow; // 2048

// Mirror of the engine's prefill loop: returns the list of absolute positions
// whose captured hidden states get committed, given (n_tot, chunk, floor-aware
// or legacy planning, watermark tracking on/off).
std::vector<int> committed_positions(int n_tot, int chunk, bool opt, int pos_base = 0) {
    std::vector<int> out;
    int hi = 0; // ctx_next_ semantics: all positions < hi committed
    for (int offset = 0; offset < n_tot; offset += chunk) {
        const int T    = std::min(chunk, n_tot - offset);
        const int pos0 = pos_base + offset;
        const int remaining_after = n_tot - (offset + T);
        if (remaining_after >= W) continue; // engine gate: chunk fully outside window
        const int end_pos = pos_base + n_tot;
        const int floor   = opt ? end_pos - W : INT32_MIN;
        const int hi_arg  = opt ? hi : INT32_MIN;
        const int skip    = DFlash2Drafter::commit_skip_rows(T, pos0, floor, hi_arg);
        for (int i = skip; i < T; ++i) out.push_back(pos0 + i);
        if (opt && pos0 <= hi && pos0 + T > hi) hi = pos0 + T;
    }
    return out;
}

std::vector<int> expect_tail(int n_tot, int pos_base = 0) {
    std::vector<int> out;
    const int beg = std::max(pos_base, pos_base + n_tot - W);
    for (int p = beg; p < pos_base + n_tot; ++p) out.push_back(p);
    return out;
}

void check_prefill_case(int n_tot, int chunk, const char* name) {
    auto got  = committed_positions(n_tot, chunk, true);
    auto want = expect_tail(n_tot);
    check(got == want, name);

    // Ring-slot equivalence: every committed position maps to a distinct slot
    // and the final ring equals the tail window exactly.
    std::vector<int> ring(W, -1);
    for (int p : committed_positions(n_tot, chunk, false)) ring[p % W] = p;
    bool ok = true;
    for (int p : expect_tail(n_tot)) ok &= (ring[p % W] == p);
    check(ok, (std::string(name) + " ring slots equivalent (legacy commits)").c_str());
}

void test_dflash2_window() {
    std::fprintf(stderr, "[2] DFlash2 context-KV sliding-window planners\n");

    // window_tail_skip basics
    check(DFlash2Drafter::window_tail_skip(100, 0, 50) == 50, "tail_skip: leading 50 skipped");
    check(DFlash2Drafter::window_tail_skip(100, 0, 200) == 100, "tail_skip: whole range skipped");
    check(DFlash2Drafter::window_tail_skip(100, 60, 50) == 0, "tail_skip: range above floor kept");
    check(DFlash2Drafter::window_tail_skip(16, 0, INT32_MIN) == 0, "tail_skip: INT32_MIN floor keeps all");

    // commit_skip_rows combines window floor + ring horizon + watermark.
    check(DFlash2Drafter::commit_skip_rows(4096, 0, 2048, INT32_MIN) == 2048,
          "4K monolithic prefill: only last 2048 committed");
    check(DFlash2Drafter::commit_skip_rows(3000, 0, INT32_MIN, INT32_MIN) == 952,
          "ring horizon keeps last 2048 of an over-window range");
    check(DFlash2Drafter::commit_skip_rows(1024, 28672, 30720, INT32_MIN) == 1024,
          "chunk fully below floor skipped entirely");
    check(DFlash2Drafter::commit_skip_rows(1024, 30720, 30720, INT32_MIN) == 0,
          "boundary chunk starting at floor kept whole");
    check(DFlash2Drafter::commit_skip_rows(100, 50, INT32_MIN, 100) == 50,
          "watermark skips already-committed prefix");
    check(DFlash2Drafter::commit_skip_rows(500, 1000, INT32_MIN, 2000) == 500,
          "watermark fully dedups a repeated commit");

    // Chunked-prefill coverage for 4K / 32K / 128K prompts.
    check_prefill_case(4096,   4096, "4K prefill: tail 2048 only");
    check_prefill_case(32768,  4096, "32K prefill (4K chunks): tail 2048 only");
    check_prefill_case(32768,  1024, "32K prefill (1K chunks): tail 2048 only");
    check_prefill_case(131072, 1024, "128K prefill (1K chunks): tail 2048 only");
    check_prefill_case(131072, 4096, "128K prefill (4K chunks): tail 2048 only");
    check_prefill_case(5000,   1024, "ragged 5K prefill: tail 2048 only");
    check_prefill_case(1000,   4096, "sub-window prefill: all rows committed");

    // Non-zero pos_base (continued sequence) — floor is absolute.
    {
        auto got  = committed_positions(3000, 1024, true, 50000);
        auto want = expect_tail(3000, 50000);
        check(got == want, "continued sequence: absolute floor respected");
    }

    // Incremental decode/verify commits: watermark dedups overlaps exactly.
    {
        int hi = 0;
        auto step = [&](int pos, int rows) {
            const int skip = DFlash2Drafter::commit_skip_rows(rows, pos, INT32_MIN, hi);
            if (pos <= hi && pos + rows > hi) hi = pos + rows;
            return skip;
        };
        check(step(0, 2048) == 0 && hi == 2048, "initial 2048 commit lands fully");
        check(step(2048, 1) == 0 && hi == 2049, "single-token decode commit extends frontier");
        check(step(2049, 8) == 0 && hi == 2057, "verify accepted-prefix commit extends frontier");
        check(step(2049, 8) == 8 && hi == 2057, "re-commit of same rows fully deduplicated");
        check(step(2055, 6) == 2 && hi == 2061, "partial overlap: only the head deduplicated");
        // Ring wraparound: a commit whose positions wrap slot 0 must keep all rows.
        check(DFlash2Drafter::commit_skip_rows(8, 2044, INT32_MIN, 0) == 0,
              "wraparound commit keeps all rows");
    }

    // Unloaded drafter: opt flag + safe commit failure without any HIP call.
    {
        DFlash2Drafter d;
        check(d.opt_enabled(), "opt enabled by default");
        d.set_opt_enabled(false);
        check(!d.opt_enabled(), "set_opt_enabled(false) flips the flag");
        d.set_opt_enabled(true);
        check(d.committed_hi() == 0, "fresh drafter has empty watermark");
        d.reset();
        check(d.committed_hi() == 0, "reset clears watermark");
        std::string err;
        check(!d.commit_context(nullptr, 4, 0, nullptr, err) && !err.empty(),
              "commit_context on unloaded drafter fails safely");
        err.clear();
        check(!d.commit_window(nullptr, 4, 0, 0, nullptr, err) && !err.empty(),
              "commit_window on unloaded drafter fails safely");
    }
}

} // namespace

int main() {
    test_vision_ondemand();
    test_dflash2_window();
    std::fprintf(stderr, "\n%s (%d passed, %d failed)\n",
                 g_fail == 0 ? "ALL PASS" : "FAILURES", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
