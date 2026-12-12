#pragma once

#include "uka/engine.hpp"
#include "uka/mix_matrix.hpp"
#include "uka/mix_reader.hpp"
#include "uka/ple_q8_loader.hpp"

#include <deque>
#include <optional>

namespace uka::mix {

class Runtime {
public:
    struct Projection {
        Matrix matrix;
        Runtime* runtime;
        uint32_t rows;
        uint32_t cols;
    };

    ~Runtime();
    bool init(unsigned max_cols, unsigned hidden, unsigned ffn, unsigned top_k,
              unsigned max_batch, bool bundle, std::vector<void*>& allocations, std::string& err);
    bool check(std::string& err);
    unsigned moe_batch() const { return moe_batch_; }
    bool use_prefill_wmma() const { return group_wmma_ != nullptr; }
    bool use_int8_wmma(unsigned tokens) const { return i8_wmma_ && tokens >= 16; }
    uint64_t int8_wmma_launches() const { return i8_wmma_launches_; }
    struct SharedProjection {
        const Matrix* matrix;
        float* y;
        unsigned rows;
    };

    void project(const Matrix& matrix, const float* x, float* y,
                 unsigned tokens, unsigned rows, unsigned cols, hipStream_t stream, bool prefill = false);
    void project_shared(const SharedProjection* projections, unsigned count, const float* x,
                        unsigned tokens, unsigned cols, hipStream_t stream, bool prefill = false);
    void embed(const Matrix& matrix, const int32_t* ids, int32_t token, float* out,
               unsigned tokens, unsigned hidden, unsigned hc, hipStream_t stream);
    void moe(const Expert* experts, const float* x, const int32_t* ids,
             const float* weights, float* shared, unsigned tokens, unsigned hidden,
             unsigned ffn, unsigned top_k, unsigned expert_count, hipStream_t stream, bool prefill);

    std::optional<MixReader> reader;
    std::optional<PleQ8Model> ple;
    std::deque<Projection> projections;

private:
    template<class... Args>
    void launch(hipFunction_t f, unsigned gx, unsigned gy, hipStream_t stream, Args... args) {
        launch_shared(f, gx, gy, 0, stream, args...);
    }

    template<class... Args>
    void launch_shared(hipFunction_t f, unsigned gx, unsigned gy, unsigned shared_bytes, hipStream_t stream, Args... args) {
        if (status_ != hipSuccess) return;
        void* params[]{&args...};
        status_ = hipModuleLaunchKernel(f, gx, gy, 1, 128, 1, 1, shared_bytes, stream, params, nullptr);
    }

    void rotate(const float* x, float* y, uint64_t groups, hipStream_t stream);
    void launch_project(const Matrix& m, const float* input, float* output, unsigned count,
                        unsigned rows, unsigned groups, hipStream_t stream);
    hipModule_t module_ = nullptr;
    hipFunction_t fwht_ = nullptr, i8_ = nullptr, i8_t2_ = nullptr, i8_t8_ = nullptr, embed_ = nullptr, routed_ = nullptr;
    hipFunction_t i8_m1_ = nullptr, i8_m1_lds_ = nullptr, i8_m1_r2_ = nullptr, i8_m1_multi_ = nullptr;
    hipFunction_t i8_tile4_ = nullptr, group_i8_ = nullptr;
    hipFunction_t group_wmma_ = nullptr, fwht_half_ = nullptr;
    hipFunction_t group_routes_ = nullptr, group_project_ = nullptr;
    RoutedGroup* groups_ = nullptr;
    unsigned* group_count_ = nullptr;
    hipFunction_t swiglu_ = nullptr, reduce_ = nullptr;
    std::array<hipFunction_t, 5> mad1_{};
    hipError_t status_ = hipSuccess;
    unsigned projection_batch_ = 0, moe_batch_ = 0;
    hipFunction_t i8_quant_ = nullptr, i8_wmma_ = nullptr;
    int8_t* i8_activation_ = nullptr;
    float* i8_activation_scales_ = nullptr;
    uint64_t i8_wmma_launches_ = 0;
    float* rotate_ = nullptr;
    float* gate_up_ = nullptr;
    float* intermediate_ = nullptr;
    float* down_ = nullptr;
};

} // namespace uka::mix

namespace uka::engine_detail {

inline void project_mix(const DeviceTensor& w, const float* x, float* y,
                        int tokens, int rows, int cols, hipStream_t stream, bool prefill = false) {
    const auto& p = *static_cast<const mix::Runtime::Projection*>(w.ptr);
    p.runtime->project(p.matrix, x, y, tokens, rows, cols, stream, prefill);
}

} // namespace uka::engine_detail
