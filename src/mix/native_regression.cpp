// Linked only into the native synthetic fixture. Interpose the production
// calls at link time so fault injection cannot affect the shipped runtime.
#include "test_fixture.hpp"
#include "../engine_internal.hpp"
#include "../checkpoint_upload.hpp"

#include <algorithm>
#include <array>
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

static void check_strided_copy(hipStream_t stream, unsigned char* dst) {
    constexpr size_t rows = 11, width = 48, spitch = 64, dpitch = 96;
    std::array<unsigned char, rows * spitch> input{};
    std::array<unsigned char, rows * dpitch> output{}, expected{};
    expected.fill(0x5a);
    for (size_t i = 0; i < input.size(); ++i) input[i] = (13 * i + i / 23) & 255;
    for (size_t r = 0; r < rows; ++r)
        std::copy_n(input.data() + r * spitch + 16, width, expected.data() + r * dpitch);
    unsigned char* src{};
    check(hipMalloc(&src, input.size()) == hipSuccess &&
          hipMemcpy(src, input.data(), input.size(), hipMemcpyHostToDevice) == hipSuccess,
          "upload strided source");
    hipStream_t origin = stream;
    auto copy = [&](size_t offset, size_t height) {
        return hipMemcpy2DAsync(dst, dpitch, src + offset, spitch, width, height,
                                hipMemcpyDeviceToDevice, origin);
    };
    check(copy(17, rows) == hipErrorInvalidValue && copy(0, SIZE_MAX) == hipErrorInvalidValue,
          "strided range checks");
    (void)hipGetLastError();
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    for (bool capture : {false, true}) {
        check(hipMemset(dst, 0x5a, output.size()) == hipSuccess, "reset strided destination");
        if (capture)
            check(hipStreamCreateWithFlags(&origin, hipStreamNonBlocking) == hipSuccess &&
                  hipStreamBeginCapture(origin, hipStreamCaptureModeRelaxed) == hipSuccess,
                  "begin strided capture");
        check(copy(16, rows) == hipSuccess, "strided copy to exact bound");
        if (capture) {
            check(hipStreamEndCapture(origin, &graph) == hipSuccess &&
                  hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess &&
                  hipGraphLaunch(exec, origin) == hipSuccess && hipStreamSynchronize(origin) == hipSuccess &&
                  hipMemcpy(output.data(), dst, output.size(), hipMemcpyDeviceToHost) == hipSuccess &&
                  output == expected, "replay strided copy on the original queue");
            // Replaying on another queue must follow its reset, without
            // looking up the now-destroyed stream or racing the next copy.
            check(hipStreamDestroy(origin) == hipSuccess &&
                  hipMemsetAsync(dst, 0x5a, output.size(), stream) == hipSuccess &&
                  hipGraphLaunch(exec, stream) == hipSuccess, "replay after capture stream release");
        }
        check(hipStreamSynchronize(stream) == hipSuccess &&
              hipMemcpy(output.data(), dst, output.size(), hipMemcpyDeviceToHost) == hipSuccess &&
              output == expected, "strided payload and padding");
    }
    check(hipFree(src) == hipSuccess && hipGraphLaunch(exec, stream) == hipErrorInvalidValue,
          "reject stale strided graph");
    check(hipGraphExecDestroy(exec) == hipSuccess && hipGraphDestroy(graph) == hipSuccess,
          "destroy strided graph");
    (void)hipGetLastError();
}

static void check_large_fill(hipStream_t stream) {
    constexpr size_t n = 1 << 16, guard = 16;
    std::array<unsigned char, n + 2 * guard> output{}, expected{};
    unsigned char* dst{};
    check(hipMalloc(&dst, output.size()) == hipSuccess, "allocate fill destination");
    check(hipMemsetAsync(dst + guard + 1, 0, n + guard, stream) == hipErrorInvalidValue,
          "reject large memset overflow");
    (void)hipGetLastError();

    hipGraph_t graph{};
    hipGraphExec_t exec{};
    check(hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed) == hipSuccess &&
          hipMemsetAsync(dst + guard, -2, n, stream) == hipSuccess &&
          hipStreamEndCapture(stream, &graph) == hipSuccess &&
          hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == hipSuccess,
          "capture large fill");
    for (bool replay : {false, true}) {
        expected.fill(0x31);
        std::fill_n(expected.begin() + guard + 1, n, 0x42);
        std::fill_n(expected.begin() + guard, n, replay ? 0xfe : 0x5a);
        check(hipMemset(dst, 0x131, output.size()) == hipSuccess &&
              hipMemsetAsync(dst + guard + 1, 0x42, n, stream) == hipSuccess &&
              (replay ? hipGraphLaunch(exec, stream)
                      : hipMemsetAsync(dst + guard, 0x15a, n, stream)) == hipSuccess &&
              hipMemcpyAsync(output.data(), dst, output.size(), hipMemcpyDeviceToHost, stream) == hipSuccess &&
              hipStreamSynchronize(stream) == hipSuccess && output == expected,
              "ordered large fill payload and guards");
    }
    check(hipFree(dst) == hipSuccess && hipGraphLaunch(exec, stream) == hipErrorInvalidValue,
          "reject stale fill graph");
    check(hipGraphExecDestroy(exec) == hipSuccess && hipGraphDestroy(graph) == hipSuccess,
          "destroy fill graph");
    (void)hipGetLastError();
}

static void check_checkpoint_upload(hipStream_t stream, uint8_t* stage, uint8_t* dev) {
    using uka::engine_detail::CheckpointUpload;
    constexpr size_t slice = 1 << 18;
    std::vector<uint8_t> expected(6 * slice, 0xa5), actual(expected.size());
    check(hipMemset(dev, 0xa5, expected.size()) == hipSuccess, "initialize checkpoint gaps");
    {
        CheckpointUpload upload(stage, 2 * slice, stream);
        size_t pos = 16;
        for (int i = 0; i < 9; ++i) {
            // Unrelated host pages, a hole on the device, several slice
            // crossings and a final partial slice.
            if (i == 3) pos += 256;
            std::vector<uint8_t> page(slice / 2 + 16, uint8_t(i + 1));
            check(upload.copy(dev, pos, page.data(), page.size()) == hipSuccess,
                  "queue checkpoint page");
            std::copy(page.begin(), page.end(), expected.begin() + pos);
            pos += page.size();
        }
        check(upload.finish() == hipSuccess, "finish checkpoint upload");
    }
    check(hipMemcpy(actual.data(), dev, actual.size(), hipMemcpyDeviceToHost) == hipSuccess &&
          actual == expected, "checkpoint pages and untouched guards");
    check(hipMemset(dev, 0xdb, slice) == hipSuccess, "poison failed publication target");
    {
        CheckpointUpload upload(stage, 2 * slice, stream);
        fault = Fault::record;
        check(upload.copy(dev, 0, expected.data(), slice) != hipSuccess && fault == Fault::none,
              "reject failed checkpoint publication");
    }
    (void)hipGetLastError();
    std::fill_n(stage, slice, 0);
    check(hipMemcpy(actual.data(), dev, slice, hipMemcpyDeviceToHost) == hipSuccess &&
          actual == expected, "failed checkpoint drains its pinned slice");
}

extern "C" size_t uka_test_stream_queue_count(hipStream_t, hipStream_t);

static void check_stream_reuse(unsigned char* dev, unsigned char* host) {
    constexpr size_t bytes = 1 << 20;
    hipEvent_t event{};
    check(hipEventCreateWithFlags(&event, hipEventDisableTiming) == hipSuccess, "reuse event");
    size_t high_water = 0;
    for (int i = 0; i < 8; ++i) {
        hipStream_t a{}, b{};
        check(hipStreamCreate(&a) == hipSuccess && hipStreamCreate(&b) == hipSuccess,
              "create concurrent streams");
        // The producer has gone away. Its event must still be valid, including
        // when its old queue now belongs to the waiting stream.
        if (i) check(hipStreamWaitEvent(a, event, 0) == hipSuccess &&
                     hipStreamWaitEvent(b, event, 0) == hipSuccess &&
                     hipEventQuery(event) == hipSuccess, "retired stream event");
        check(hipMemsetAsync(dev, i + 1, bytes, a) == hipSuccess &&
              hipMemsetAsync(dev + bytes, i + 2, bytes, b) == hipSuccess &&
              hipMemcpyAsync(host, dev, bytes, hipMemcpyDeviceToHost, a) == hipSuccess &&
              hipMemcpyAsync(host + bytes, dev + bytes, bytes, hipMemcpyDeviceToHost, b) == hipSuccess &&
              hipEventRecord(event, a) == hipSuccess, "submit before stream destroy");
        const size_t count = uka_test_stream_queue_count(a, b);
        if (!i) high_water = count;
        check(count >= 2 && count == high_water, "bound queue count by concurrent streams");
        check(hipStreamDestroy(b) == hipSuccess && hipStreamDestroy(a) == hipSuccess &&
              std::all_of(host, host + bytes, [i](auto x) { return x == i + 1; }) &&
              std::all_of(host + bytes, host + 2 * bytes, [i](auto x) { return x == i + 2; }),
              "stream destroy drains both queues");
    }
    check(hipEventDestroy(event) == hipSuccess, "release reuse event");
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
    // Pageable destinations must be ready on return, even for the async
    // shim entry point. Exercise an unaligned source and a partial last slice.
    for (size_t i = 0; i < n; ++i) host[i] = uint8_t((i >> 20) + i * 17);
    check(hipMemcpyAsync(dev, host, n, hipMemcpyHostToDevice, stream) == hipSuccess,
          "stage readback pattern");
    for (size_t count : {size_t(65535), size_t(65536), size_t(1 << 20), n - 5}) {
        std::vector<uint8_t> out(count + 2, 0xda);
        check(hipMemcpyAsync(out.data() + 1, dev + 3, count, hipMemcpyDeviceToHost, stream) == hipSuccess &&
              out.front() == 0xda && out.back() == 0xda &&
              std::equal(out.begin() + 1, out.end() - 1, host + 3), "pageable readback and guards");
    }
    check_strided_copy(stream, dev);
    check_large_fill(stream);
    check_checkpoint_upload(stream, host, dev);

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
    check_stream_reuse(dev, host);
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
