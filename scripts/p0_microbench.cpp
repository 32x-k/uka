#include "uka/exl3.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
constexpr int kRows[] = {1, 2, 4, 6, 8, 16};

void check(hipError_t status) {
    if (status != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(status));
        std::exit(1);
    }
}

template <typename T>
T* alloc(size_t count) {
    T* ptr = nullptr;
    check(hipMalloc(&ptr, count * sizeof(T)));
    return ptr;
}

const void* upload(const void* src, size_t bytes) {
    auto* ptr = alloc<char>(bytes);
    check(hipMemcpy(ptr, src, bytes, hipMemcpyHostToDevice));
    return ptr;
}

void gemm(const char* model, const char* arch, int iters, bool profile) {
    int count;
    check(hipGetDeviceCount(&count));
    int dev = -1;
    hipDeviceProp_t props{};
    for (int i = 0; i < count; ++i) {
        check(hipGetDeviceProperties(&props, i));
        if (std::string(props.gcnArchName).starts_with(arch)) {
            dev = i;
            break;
        }
    }
    if (dev < 0) std::exit(1);
    check(hipSetDevice(dev));

    uka::Exl3Checkpoint ckpt;
    std::string error;
    if (!ckpt.open(model, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        std::exit(1);
    }

    hipStream_t stream;
    hipEvent_t begin, end;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    check(hipEventCreate(&begin));
    check(hipEventCreate(&end));

    const char* projections[] = {
        "0.mlp.experts.0.gate_proj",
        "0.mlp.experts.0.up_proj",
        "0.mlp.experts.0.down_proj",
        "3.self_attn.q_proj",
        "0.linear_attn.in_proj_qkv",
    };
    for (const auto* projection : projections) {
        if (profile && projection != projections[0]) continue;
        uka::Exl3Matrix w;
        if (!ckpt.matrix(std::string("model.language_model.layers.") + projection, w, error)) {
            std::fprintf(stderr, "%s\n", error.c_str());
            std::exit(1);
        }
        w.trellis = upload(w.trellis, w.trellis_bytes);
        w.suh = upload(w.suh, 2 * w.cols);
        w.svh = upload(w.svh, 2 * w.rows);
        auto* x = alloc<_Float16>(16 * w.cols);
        auto* scratch = alloc<_Float16>(16 * w.cols);
        auto* y = alloc<float>(16 * w.rows);
        check(hipMemset(x, 0x38, 2 * 16 * w.cols));
        check(hipDeviceSynchronize());
        for (int m : kRows) {
            if (profile && m != 4 && m != 16) continue;
            // Include an FP16-input GEMV baseline and the WMMA entry point.
            for (bool wmma : {false, true}) {
                if (wmma ? m < 8 : m > 8) continue;
                auto launch = [&] {
                    check(wmma ? uka::launch_exl3_gemm_wmma(w, x, y, scratch, m, stream)
                               : uka::launch_exl3_gemv_f16(w, x, y, scratch, m, stream));
                };
                for (int i = 0; i < (profile ? 0 : 30); ++i) launch();
                check(hipEventRecord(begin, stream));
                for (int i = 0; i < iters; ++i) launch();
                check(hipEventRecord(end, stream));
                check(hipEventSynchronize(end));
                float ms;
                check(hipEventElapsedTime(&ms, begin, end));
                const double us = 1000.0 * ms / iters;
                const size_t bytes = w.trellis_bytes + 2ull * (w.cols + w.rows);
                std::printf("GEMM %s %s %s %d %d %d %d %zu %.6f %.6f\n", arch,
                            projection, wmma ? "wmma" : "gemv_f16", m, w.rows, w.cols,
                            w.bits_x2(), bytes, us, bytes / (us * 1000.0));
            }
        }
        check(hipFree(x));
        check(hipFree(y));
        check(hipFree(scratch));
        check(hipFree(const_cast<void*>(w.trellis)));
        check(hipFree(const_cast<void*>(w.suh)));
        check(hipFree(const_cast<void*>(w.svh)));
    }
}

void rtt(int iters) {
    int count;
    check(hipGetDeviceCount(&count));
    if (count != 2) std::exit(1);
    void* dev[2];
    hipStream_t stream[2];
    hipDeviceProp_t props[2];
    constexpr size_t capacity = 160 * 1024;
    for (int i = 0; i < 2; ++i) {
        check(hipGetDeviceProperties(&props[i], i));
        check(hipSetDevice(i));
        dev[i] = alloc<char>(capacity);
        check(hipStreamCreateWithFlags(&stream[i], hipStreamNonBlocking));
    }
    char* host;
    check(hipHostMalloc(&host, capacity));
    for (int start : {0, 1}) {
        const int other = 1 - start;
        int peer[2];
        hipError_t enable[2] = {hipSuccess, hipSuccess};
        for (int i = 0; i < 2; ++i) {
            check(hipDeviceCanAccessPeer(&peer[i], i, 1 - i));
            if (peer[i]) {
                check(hipSetDevice(i));
                enable[i] = hipDeviceEnablePeerAccess(1 - i, 0);
                if (enable[i] == hipErrorPeerAccessAlreadyEnabled) enable[i] = hipSuccess;
            }
        }
        std::printf("PEER %s %s %d %d %d %d\n", props[start].gcnArchName,
                    props[other].gcnArchName, peer[start], peer[other], enable[start], enable[other]);
        for (bool direct : {false, true}) {
            if (direct && (!peer[0] || !peer[1] || enable[0] || enable[1])) continue;
            for (bool fp32_return : {false, true}) {
                for (int m = 1; m <= 16; ++m) {
                    const size_t bytes = 5120 * m;
                    const size_t returned = fp32_return ? 2 * bytes : bytes;
                    check(hipSetDevice(start));
                    check(hipMemset(dev[start], 0, returned));
                    check(hipMemset(dev[start], 0x5a, bytes));
                    check(hipDeviceSynchronize());
                    check(hipSetDevice(other));
                    check(hipMemset(dev[other], 0x5a, returned));
                    check(hipMemset(dev[other], 0, bytes));
                    check(hipDeviceSynchronize());
                    auto copy = [&](int from, int to, size_t size) {
                        check(hipSetDevice(from));
                        if (direct) {
                            check(hipMemcpyPeerAsync(dev[to], to, dev[from], from, size, stream[from]));
                        } else {
                            check(hipMemcpyAsync(host, dev[from], size, hipMemcpyDeviceToHost, stream[from]));
                        }
                        check(hipStreamSynchronize(stream[from]));
                        if (!direct) {
                            check(hipSetDevice(to));
                            check(hipMemcpyAsync(dev[to], host, size, hipMemcpyHostToDevice, stream[to]));
                            check(hipStreamSynchronize(stream[to]));
                        }
                    };
                    std::vector<double> samples;
                    samples.reserve(iters);
                    for (int i = -30; i < iters; ++i) {
                        const auto begin = Clock::now();
                        copy(start, other, bytes);
                        copy(other, start, returned);
                        const auto end = Clock::now();
                        if (i >= 0) samples.push_back(std::chrono::duration<double, std::micro>(end - begin).count());
                    }
                    check(hipSetDevice(start));
                    check(hipMemcpy(host, dev[start], returned, hipMemcpyDeviceToHost));
                    if (!std::all_of(host, host + returned, [](char x) { return x == 0x5a; })) std::exit(1);
                    std::sort(samples.begin(), samples.end());
                    const double median = samples[iters / 2];
                    std::printf("RTT %s %s %s %d %zu %zu %.6f %.6f %.6f\n",
                                props[start].gcnArchName, props[other].gcnArchName,
                                direct ? "peer" : "host_staged", m, bytes, returned, median,
                                samples[(iters - 1) * 95 / 100], (bytes + returned) / (1000 * median));
                }
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "rtt") {
        const int iters = std::atoi(argv[2]);
        if (iters < 1) return 2;
        rtt(iters);
        return 0;
    }
    if (argc != 5 && argc != 6) return 2;
    if (std::string(argv[1]) != "gemm") return 2;
    const int iters = std::atoi(argv[4]);
    if (iters < 1) return 2;
    gemm(argv[2], argv[3], iters, argc == 6);
}
