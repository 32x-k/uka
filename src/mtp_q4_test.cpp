#include "uka/mtp.hpp"
#include "mtp_q4.hpp"
#include <cstdio>
#include <string_view>

using namespace uka;

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "Failed: %s\n", #expr); return 1; } } while (0)
#define HIP(call) CHECK((call) == hipSuccess)

static int gpu_test() {
    // Exactly representable dot products. Gate = 32 (SiLU rounds to 32),
    // up = 2 or 3, down selects one intermediate, with reversed expert IDs.
    struct Data {
        mtp_q4::Block gate[64], up[64], down[64];
        int32_t ids[2];
        float weights[2], x[32], logits[64], inter[64];
        __half out[32];
    } h{};
    h.ids[0] = 1;
    h.weights[0] = 0.25f;
    h.weights[1] = 0.75f;
    for (int i = 0; i < 32; ++i) h.x[i] = 1;
    for (int i = 0; i < 64; ++i) {
        h.gate[i].d = h.up[i].d = h.down[i].d = 0x3c00;
        std::memset(h.gate[i].qs, 0x99, 16);
        std::memset(h.up[i].qs, 0x88, 16);
        std::memset(h.down[i].qs, 0x88, 16);
        h.up[i].qs[i % 16] = i < 32 ? 0xa8 : 0x8b;
        h.down[i].qs[i % 16] = 0x89;
    }
    Data* d = nullptr;
    hipStream_t stream;
    hipGraph_t graph;
    hipGraphExec_t exec;
    HIP(hipMalloc(&d, sizeof(h)));
    HIP(hipMemcpy(d, &h, sizeof(h), hipMemcpyHostToDevice));
    HIP(hipStreamCreate(&stream));
    HIP(hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed));
    kernels::launch_mtp_head_q4(d->up, d->x, d->logits, 64, 32, stream);
    kernels::launch_mtp_moe_q4(d->gate, d->up, d->down, d->x, d->ids, d->weights,
                               d->inter, d->out, 32, 32, 2, 2, stream);
    HIP(hipStreamEndCapture(stream, &graph));
    HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int pass = 0; pass < 2; ++pass) {
        HIP(hipMemsetAsync(d->logits, 0, sizeof(h.logits), stream));
        HIP(hipMemsetAsync(d->out, 0, sizeof(h.out), stream));
        HIP(hipGraphLaunch(exec, stream));
        HIP(hipStreamSynchronize(stream));
        HIP(hipMemcpy(&h, d, sizeof(h), hipMemcpyDeviceToHost));
        for (int i = 0; i < 64; ++i) {
            CHECK(h.logits[i] == (i < 32 ? 2 : 3));
            CHECK(h.inter[i] == (i < 32 ? 96 : 64));
        }
        for (auto v : h.out) CHECK(__half2float(v) == 72);
    }
    HIP(hipGraphExecDestroy(exec));
    HIP(hipGraphDestroy(graph));
    HIP(hipStreamDestroy(stream));
    HIP(hipFree(d));
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--gpu") return gpu_test();
    CHECK(argc == 1);
    BlockQ8_0 in[3]{};
    mtp_q4::Block out[3]{};
    auto convert = [&]() {
        return mtp_q4::pack(reinterpret_cast<const uint8_t*>(in), reinterpret_cast<uint8_t*>(out), 3);
    };
    in[1].d = in[2].d = 0x3c00;
    in[1].qs[0] = -128;
    in[1].qs[16] = 127;
    in[2].qs[15] = 80;
    in[2].qs[31] = -20;
    CHECK(convert());
    CHECK(out[0].d == 0);
    for (auto q : out[0].qs) CHECK(q == 0x88);
    CHECK(out[1].d == 0x4c00 && out[1].qs[0] == 0xf0);
    CHECK(out[2].d == 0xc900 && out[2].qs[15] == 0xa0);
    in[2].d = 0x7e00;
    CHECK(!convert());
    return 0;
}
