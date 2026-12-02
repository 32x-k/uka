// CPU-only dispatch/boundary test for include/uka/prefill_gemm_policy.hpp.
// This models the launch_gemm decision tree without initializing HIP.

#include "uka/prefill_gemm_policy.hpp"

#include <cstdio>

namespace {

using uka::TensorType;
using uka::kernels::PrefillGemmPath;
using uka::kernels::PrefillGemmV5Path;
using uka::kernels::prefill_gemm_v5_env_enabled;
using uka::kernels::select_prefill_gemm;
using uka::kernels::select_prefill_gemm_v5;

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* name) {
    if (cond) {
        ++g_pass;
        std::printf("  PASS %s\n", name);
    } else {
        ++g_fail;
        std::printf("  FAIL %s\n", name);
    }
}

} // namespace

int main() {
    // Baseline WMMA eligibility and exact tile-width boundary.
    check(select_prefill_gemm(TensorType::F32, 15, 64, 32) == PrefillGemmPath::Tile8,
          "baseline T<16 stays on tile8");
    check(select_prefill_gemm(TensorType::F32, 16, 64, 32) == PrefillGemmPath::Wmma64,
          "baseline T=16/N=64/K32 selects WMMA64");
    check(select_prefill_gemm(TensorType::F32, 16, 127, 32) == PrefillGemmPath::Wmma64,
          "baseline N=127 selects WMMA64");
    check(select_prefill_gemm(TensorType::F32, 16, 128, 32) == PrefillGemmPath::Wmma128,
          "baseline N=128 selects WMMA128");
    check(select_prefill_gemm(TensorType::BF16, 16, 127, 32) == PrefillGemmPath::Gemv,
          "baseline BF16 N<128 never enters the F32 WMMA kernel");
    check(select_prefill_gemm(TensorType::BF16, 16, 128, 32) == PrefillGemmPath::Wmma128,
          "baseline BF16 N=128 selects WMMA128");
    check(select_prefill_gemm(TensorType::F32, 16, 128, 31) == PrefillGemmPath::Tile8,
          "baseline K not multiple of 32 stays off WMMA");

    // Exact-T precedence after WMMA rejection.
    check(select_prefill_gemm(TensorType::F32, 4, 512, 2560) == PrefillGemmPath::ExactT,
          "baseline F32 T=4 N<=512 uses exact-T kernel");
    check(select_prefill_gemm(TensorType::F32, 4, 513, 2560) == PrefillGemmPath::Tile8,
          "baseline F32 T=4 N>512 falls through to tile8");
    check(select_prefill_gemm(TensorType::UKA_Q8, 6, 10240, 320) == PrefillGemmPath::ExactT,
          "baseline UKA_Q8 exact-T does not depend on N<=512");

    // v5 dense WMMA policy: padded skinny-N shapes use the 64-column tile,
    // wide/exact shapes use the pipelined 128-column tile, quantized types are untouched.
    check(select_prefill_gemm_v5(TensorType::BF16, 256, 320, 10240) == PrefillGemmV5Path::Wmma64,
          "v5 BF16 hc down skinny-N selects WMMA64");
    check(select_prefill_gemm_v5(TensorType::F32, 256, 512, 2560) == PrefillGemmV5Path::Wmma128Pipeline,
          "v5 F32 router exact-128 multiple keeps pipelined WMMA128");
    check(select_prefill_gemm_v5(TensorType::BF16, 256, 10240, 320) == PrefillGemmV5Path::Wmma128Pipeline,
          "v5 BF16 hc up wide-N selects pipelined WMMA128");
    check(select_prefill_gemm_v5(TensorType::F32, 256, 1024, 2560) == PrefillGemmV5Path::Wmma128Pipeline,
          "v5 F32 wide-N selects pipelined WMMA128");
    check(select_prefill_gemm_v5(TensorType::BF16, 64, 320, 10240) == PrefillGemmV5Path::Wmma128Pipeline,
          "v5 skinny-N WMMA64 requires enough rows to improve CTA count");
    check(select_prefill_gemm_v5(TensorType::UKA_Q8, 256, 320, 10240) == PrefillGemmV5Path::Baseline,
          "v5 leaves UKA_Q8 WMMA dispatch bitwise unchanged");

    // v5 FP32 tile8 row reuse; exact-T and malformed-K cases stay unchanged.
    check(select_prefill_gemm_v5(TensorType::F32, 256, 48, 2560) == PrefillGemmV5Path::Tile8Rows4,
          "v5 F32 alpha/beta tile8 selects four-row kernel");
    check(select_prefill_gemm_v5(TensorType::F32, 256, 16, 10240) == PrefillGemmV5Path::Tile8Rows4,
          "v5 F32 tile8 selects four-row kernel at N=16 boundary");
    check(select_prefill_gemm_v5(TensorType::F32, 256, 4, 10240) == PrefillGemmV5Path::Baseline,
          "v5 F32 inject tiny-N tile8 remains baseline");
    check(select_prefill_gemm_v5(TensorType::F32, 256, 20, 10240) == PrefillGemmV5Path::Baseline,
          "v5 F32 tile8 partial row group remains baseline");
    check(select_prefill_gemm_v5(TensorType::F32, 4, 48, 2560) == PrefillGemmV5Path::Baseline,
          "v5 exact-T small-T path remains exact-T baseline");
    check(select_prefill_gemm_v5(TensorType::F32, 256, 48, 2558) == PrefillGemmV5Path::Baseline,
          "v5 tile8 rows4 requires four-byte row alignment");
    check(select_prefill_gemm_v5(TensorType::Q8_0, 256, 48, 2560) == PrefillGemmV5Path::Baseline,
          "v5 leaves Q8_0 tile8 unchanged");

    // Environment parser: v5 is default-on; 0/off/false explicitly disable it.
    check(prefill_gemm_v5_env_enabled(nullptr), "env unset enables v5 by default");
    check(prefill_gemm_v5_env_enabled(""), "env empty keeps v5 enabled");
    check(!prefill_gemm_v5_env_enabled("0"), "env 0 disables v5");
    check(!prefill_gemm_v5_env_enabled("off"), "env off disables v5");
    check(!prefill_gemm_v5_env_enabled("false"), "env false disables v5");
    check(prefill_gemm_v5_env_enabled("1"), "env 1 enables v5");
    check(prefill_gemm_v5_env_enabled("true"), "env non-zero text enables v5");

    std::printf("\n%d passed, %d failed\n", g_pass, g_fail);
    return g_fail ? 1 : 0;
}
