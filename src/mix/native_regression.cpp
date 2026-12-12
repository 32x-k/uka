// Linked only into the native synthetic fixture. Interpose the production
// calls at link time so fault injection cannot affect the shipped runtime.
#include "test_fixture.hpp"
#include "../engine_internal.hpp"

#include <algorithm>
#include <cstdlib>
#include <unistd.h>

namespace {
using uka::mix::test::check;
enum class Fault { none, copy, record, query, launch, capture, sync_ok, sync_timeout };
Fault fault = Fault::none;

bool inject(Fault operation) {
    if (fault != operation) return false;
    fault = Fault::none;
    return true;
}
} // namespace

void fail_next_capture() { fault = Fault::capture; }

extern "C" {
hipError_t __real_hipStreamSynchronize(hipStream_t);
hipError_t __wrap_hipStreamSynchronize(hipStream_t stream) {
    if (inject(Fault::sync_ok)) return hipSuccess;
    if (inject(Fault::sync_timeout)) return hipErrorUnknown; // Native QueueTimeout
    return __real_hipStreamSynchronize(stream);
}
hipError_t __real_hipStreamBeginCapture(hipStream_t, hipStreamCaptureMode);
hipError_t __wrap_hipStreamBeginCapture(hipStream_t s, hipStreamCaptureMode mode) {
    if (inject(Fault::capture)) return hipErrorInvalidValue;
    return __real_hipStreamBeginCapture(s, mode);
}
hipError_t __real_hipMemcpyAsync(void*, const void*, size_t, hipMemcpyKind, hipStream_t);
hipError_t __real_hipEventRecord(hipEvent_t, hipStream_t);
hipError_t __real_hipEventQuery(hipEvent_t);
hipError_t __real_hipGraphLaunch(hipGraphExec_t, hipStream_t);

hipError_t __wrap_hipMemcpyAsync(void* dst, const void* src, size_t n, hipMemcpyKind kind, hipStream_t s) {
    if (inject(Fault::copy)) return hipErrorInvalidValue;
    return __real_hipMemcpyAsync(dst, src, n, kind, s);
}
hipError_t __wrap_hipEventRecord(hipEvent_t e, hipStream_t s) {
    if (inject(Fault::record)) return hipErrorInvalidValue;
    return __real_hipEventRecord(e, s);
}
hipError_t __wrap_hipEventQuery(hipEvent_t e) {
    if (inject(Fault::query)) return hipErrorInvalidValue;
    return __real_hipEventQuery(e);
}
hipError_t __wrap_hipGraphLaunch(hipGraphExec_t g, hipStream_t s) {
    if (inject(Fault::launch)) return hipErrorInvalidValue;
    return __real_hipGraphLaunch(g, s);
}
}

void check_offload_wait() {
    using uka::engine_detail::wait_verify_batch;
    // No KFD device is needed. A null event also rejects accidental polling.
    fault = Fault::sync_ok;
    check(wait_verify_batch(nullptr, nullptr, true) == hipSuccess && fault == Fault::none,
          "offload prefill must synchronize the stream");
    fault = Fault::sync_timeout;
    check(wait_verify_batch(nullptr, nullptr, true) == hipErrorUnknown && fault == Fault::none,
          "offload prefill must propagate a native queue timeout");
    fault = Fault::record;
    check(wait_verify_batch(nullptr, nullptr, false) == hipErrorInvalidValue && fault == Fault::none,
          "ordinary verify retains event ordering");
}

void check_native_transfers() {
    hipStream_t stream{};
    hipEvent_t event{};
    unsigned char *dev{}, *host{};
    constexpr size_t n = (8 << 20) + 13;
    check(hipStreamCreate(&stream) == hipSuccess &&
          hipEventCreateWithFlags(&event, hipEventDisableTiming) == hipSuccess &&
          hipMalloc(&dev, n) == hipSuccess && hipHostMalloc(&host, n) == hipSuccess, "native buffers");
    // No compute on this stream before the first D2H record.
    check(hipMemset(dev, 0x5a, n) == hipSuccess &&
          hipMemcpyAsync(host, dev, n, hipMemcpyDeviceToHost, stream) == hipSuccess &&
          hipEventRecord(event, stream) == hipSuccess &&
          hipEventSynchronize(event) == hipSuccess && hipEventQuery(event) == hipSuccess &&
          std::all_of(host, host + n, [](unsigned char x) { return x == 0x5a; }), "SDMA-only event");

    const size_t page = sysconf(_SC_PAGESIZE);
    auto* raw = static_cast<unsigned char*>(std::aligned_alloc(page, page));
    check(raw && hipHostRegister(raw + 5, 64, 0) == hipSuccess, "unaligned registration");
    check(hipMemcpy(dev, raw + 53, 16, hipMemcpyHostToDevice) == hipSuccess &&
          hipMemcpy(dev, raw + 53, 17, hipMemcpyHostToDevice) == hipErrorInvalidValue &&
          hipMemcpy(dev, raw + 4, 1, hipMemcpyHostToDevice) == hipErrorInvalidValue,
          "registration must exclude page padding");
    check(hipHostUnregister(raw + 5) == hipSuccess, "unregister");
    std::free(raw);
    (void)hipGetLastError();

    hipGraph_t graph{};
    hipGraphExec_t exec{};
    for (bool capture : {false, true}) {
        if (capture) check(hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed) == hipSuccess, "capture");
        auto copy = [&](size_t d, size_t s) {
            return hipMemcpyAsync(dev + d, host + s, 16, hipMemcpyHostToDevice, stream);
        };
        check(copy(n - 16, n - 16) == hipSuccess, "exact copy");
        check(copy(n - 15, 0) == hipErrorInvalidValue, "destination overflow");
        check(copy(0, n - 15) == hipErrorInvalidValue, "source overflow");
        check(hipMemsetAsync(dev + n - 16, 7, 16, stream) == hipSuccess, "exact memset");
        check(hipMemsetAsync(dev + n - 16, 7, 17, stream) == hipErrorInvalidValue, "memset overflow");
        (void)hipGetLastError();
        if (capture) check(hipStreamEndCapture(stream, &graph) == hipSuccess, "end capture");
    }
    check(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess &&
          hipGraphLaunch(exec, stream) == hipSuccess && hipStreamSynchronize(stream) == hipSuccess,
          "valid transfer replay");
    check(hipHostFree(host) == hipSuccess && hipGraphLaunch(exec, stream) == hipErrorInvalidValue,
          "freed copy source must invalidate lowered graph");
    check(hipGraphExecDestroy(exec) == hipSuccess && hipGraphDestroy(graph) == hipSuccess &&
          hipFree(dev) == hipSuccess && hipEventDestroy(event) == hipSuccess &&
          hipStreamDestroy(stream) == hipSuccess, "release native transfer fixture");
}

void check_native_errors(uka::UkaEngine& engine, const std::string& path) {
    for (auto op : {Fault::copy, Fault::record, Fault::query, Fault::launch}) {
        if (op == Fault::launch && std::getenv("UKA_NO_GRAPH")) continue;
        std::string err;
        int32_t next = -1;
        check(engine.load(path, 512, 0, err), err);
        check(engine.prefill_tokens({0, 1, 0}, next, err), err);
        fault = op;
        const bool ok = op == Fault::launch ? engine.forward_token(0, next, err)
                                            : engine.prefill_tokens({1, 0, 1}, next, err);
        check(!ok && !err.empty() && fault == Fault::none, "GPU error propagation");
        int hit = 0;
        check(!engine.prefill_tokens_cached({0, 1, 0}, next, hit, err) &&
              err.find("reload required") != std::string::npos, "failed KV must not be reused");
    }
}
