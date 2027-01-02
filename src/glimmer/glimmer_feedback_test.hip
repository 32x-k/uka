// GPU-only tests. Both direct workers and the HIP runner use this object.
#include "glimmer_rerank.hpp"
#include "glimmer_feedback_cases.hpp"
#include "uka/glimmer_drafter.hpp"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace uka::glimmer;
namespace control = uka::glimmer::gpu::spec;
using control::Choice;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template <class T> struct TestBuffer {
    T* ptr = nullptr;
    size_t size;
    explicit TestBuffer(size_t count) : size(count * sizeof(T)) {
        check(hipMalloc(&ptr, size) == hipSuccess, "alloc");
    }
    TestBuffer(const TestBuffer&) = delete;
    TestBuffer& operator=(const TestBuffer&) = delete;
    ~TestBuffer() { (void)hipFree(ptr); }
    void push(const T* from) const {
        check(hipMemcpy(ptr, from, size, hipMemcpyHostToDevice) == hipSuccess, "upload");
    }
    void pull(T* to) const {
        check(hipMemcpy(to, ptr, size, hipMemcpyDeviceToHost) == hipSuccess, "download");
    }
};

void test_selection() {
    constexpr int vocab = 529;
    constexpr int rank = control::rank;
    constexpr int k = control::keep;
    std::mt19937 gen(831095);
    std::uniform_real_distribution<float> draw(-1.0f, 1.0f);
    std::vector<uint16_t> pred(vocab * rank), succ(vocab * rank);
    for (auto* code : {&pred, &succ}) {
        for (auto& x : *code)
            x = std::bit_cast<uint32_t>(draw(gen)) >> 16;
    }
    TestBuffer<uint16_t> before(pred.size()), after(succ.size());
    before.push(pred.data());
    after.push(succ.data());
    TestBuffer<control::State> memory(1);
    for (int n : {3, 7, 15}) {
        std::vector<Choice> best(n * k);
        std::vector<float> gates(n * rank), scores(n * k * k), logits(n * vocab);
        std::vector<int32_t> expected(n), order(vocab);
        TestBuffer<float> factors(gates.size()), pairs(scores.size());
        TestBuffer<Choice> top(best.size());
        for (int mode = 0; mode < 10; ++mode) {
            for (auto& x : gates)
                x = mode == 1 || mode == 2 ? 0.0f : draw(gen);
            for (auto& x : logits)
                x = mode == 1 ? -0.0f : draw(gen);
            if (mode == 1) logits[6] = 0.0f;
            if (mode == 2) logits[vocab - 1] = logits[50] = 10.0f;
            for (int r = 0; r < n; ++r) {
                const float* x = logits.data() + r * vocab;
                std::iota(order.begin(), order.end(), 0);
                std::partial_sort(order.begin(), order.begin() + k, order.end(), [=](int a, int b) {
                    return x[a] > x[b] || (x[a] == x[b] && a < b);
                });
                for (int i = 0; i < k; ++i)
                    best[r * k + i] = {x[order[i]], order[i]};
            }
            control::State state;
            state.vocab = vocab;
            state.anchor = vocab - 1;
            if (mode == 3) best.back().id = -1;
            if (mode == 4) best.back().id = vocab;
            if (mode == 5) best.back().id = best[best.size() - 2].id;
            if (mode == 6) best.back().score = NAN;
            if (mode == 7) gates.back() = INFINITY;
            if (mode == 8) state.anchor = -1;
            if (mode == 9) state.anchor = vocab;
            memory.push(&state);
            top.push(best.data());
            factors.push(gates.data());
            control::rerank(hipStreamPerThread, memory.ptr, top.ptr, n, before.ptr, after.ptr,
                            factors.ptr, pairs.ptr);
            check(hipGetLastError() == hipSuccess, "launch");
            check(hipStreamSynchronize(hipStreamPerThread) == hipSuccess, "sync");
            memory.pull(&state);
            if (mode >= 3) {
                check(state.route.error == 4 && state.route.next == control::stop, "bad state");
                continue;
            }
            check(state.route.error == 0, "rejected valid state");
            pairs.pull(scores.data());
            drafter_select(logits, n, vocab, gates, rank, pred, succ, state.anchor, k, expected);
            check(std::equal(expected.begin(), expected.end(), state.tokens + 1), "bad choice");
            for (int r = 0; r < n; ++r) {
                for (int i = 0; i < k; ++i) {
                    const int a = r ? best[(r - 1) * k + i].id : state.anchor;
                    auto bf = [](uint16_t x) { return std::bit_cast<float>(uint32_t(x) << 16); };
                    for (int j = 0; j < k; ++j) {
                        const int b = best[r * k + j].id;
                        double sum = 0;
                        for (int u = 0; u < rank; ++u)
                            sum += double(bf(pred[a * rank + u])) * double(gates[r * rank + u]) *
                                   double(bf(succ[b * rank + u]));
                        const float want = logits[r * vocab + b] + static_cast<float>(sum);
                        check(std::bit_cast<uint32_t>(want) ==
                                  std::bit_cast<uint32_t>(scores[(r * k + i) * k + j]),
                              "bad score");
                    }
                }
            }
        }
        std::printf("gpu checked %d pair scores, %d choices, 7 negative cases\n", n * k * k * 3,
                    n * 3);
    }
}

namespace cases = uka::glimmer::gpu::feedback_test;
__global__ void advance(cases::Case* items) { cases::run(items[blockIdx.x]); }
} // namespace

void test_gpu_feedback() {
    auto all = cases::cases();
    TestBuffer<cases::Case> mem(all.size());
    mem.push(all.data());
    advance<<<all.size(), 1>>>(mem.ptr);
    check(hipGetLastError() == hipSuccess, "feedback launch");
    check(hipDeviceSynchronize() == hipSuccess, "feedback sync");
    mem.pull(all.data());
    cases::verify(all);
    cases::negative(all);
    std::printf("GPU speculative transitions checked %zu cases\n", all.size());
    test_selection();
}
