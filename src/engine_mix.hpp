#pragma once

#include "uka/engine.hpp"
#include "uka/mix_matrix.hpp"
#include "uka/mix_reader.hpp"
#include "uka/ple_q8_loader.hpp"

#include <deque>
#include <optional>

namespace uka::mix {

inline int head_top_k(const SamplingParams& p) {
    return p.temperature > 0 && !p.tool_guard && !p.grammar && p.top_k > 0 && p.top_k <= 128 &&
           p.repetition_penalty == 1 && !p.frequency_penalty && !p.presence_penalty ? p.top_k : 0;
}

class Runtime {
public:
    // Only dense projections can use the four-group layout. Keep routed
    // descriptors (including their device ABI) unchanged.
    struct DenseMatrix : Matrix {
        bool g4 = false;
    };
    struct Projection {
        DenseMatrix matrix;
        Runtime* runtime;
        uint32_t rows;
        uint32_t cols;
    };

    ~Runtime();
    bool init(PrefillWmma wmma, unsigned max_cols, unsigned hidden, unsigned ffn, unsigned top_k, unsigned experts,
              unsigned max_batch, bool bundle, std::vector<void*>& allocations, std::string& err);
    bool check(std::string& err);
    bool index_head(const Projection& head, unsigned vocab, uint64_t available, hipStream_t stream,
                    std::vector<void*>& allocations, std::string& err);
    bool prepare_top_head(hipStream_t stream, std::vector<void*>& allocations, std::string& err);
    bool top_head(const float* input, float* scores, int k, hipStream_t stream);
    bool greedy_head(const float* input, float* scores, hipStream_t stream);
    unsigned moe_batch() const { return moe_batch_; }
    bool use_prefill_wmma() const { return group_wmma_ != nullptr; }
    bool use_int8_wmma(unsigned tokens) const { return i8_wmma_ && tokens >= 16; }
    uint64_t int8_wmma_launches() const { return i8_wmma_launches_; }
    struct SharedProjection {
        const DenseMatrix* matrix;
        float* y;
        unsigned rows;
    };

    void hc_prefill(const void* down, const void* up, const float* x, float* lo, float* mixed,
                    float* scratch, unsigned slot, bool first, hipStream_t stream);
    void hc_down(const void* weights, const float* x, float* y, float* scratch, hipStream_t stream);
    void project(const DenseMatrix& matrix, const float* x, float* y,
                 unsigned tokens, unsigned rows, unsigned cols, hipStream_t stream, bool prefill = false);
    void project_shared(const SharedProjection* projections, unsigned count, const float* x,
                        unsigned tokens, unsigned cols, hipStream_t stream, bool prefill = false,
                        const float* swiglu_up = nullptr);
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
    void launch_project(const DenseMatrix& m, const float* input, float* output, unsigned count,
                        unsigned rows, unsigned groups, hipStream_t stream);
    hipModule_t module_ = nullptr;
    hipFunction_t fwht_ = nullptr, i8_ = nullptr, i8_t2_ = nullptr, i8_t8_ = nullptr, embed_ = nullptr, routed_ = nullptr;
    hipFunction_t i8_m1_ = nullptr, i8_m1_lds_ = nullptr, i8_m1_r2_ = nullptr, i8_m1_multi_ = nullptr;
    hipFunction_t i8_tile4_ = nullptr, group_i8_ = nullptr;
    hipFunction_t group_wmma_ = nullptr, fwht_half_ = nullptr;
    hipFunction_t group_routes_ = nullptr, group_project_ = nullptr;
    hipFunction_t hc_down_silu_ = nullptr, hc_up_ = nullptr;
    hipFunction_t hc_pack_ = nullptr, hc_down_ = nullptr;
    uint8_t* groups_ = nullptr;
    unsigned* group_count_ = nullptr;
    hipFunction_t g4_ = nullptr, g4_multi_ = nullptr, g4_down_ = nullptr, g4_tile_ = nullptr;
    hipFunction_t head_pack_ = nullptr, head_start_ = nullptr, head_score_ = nullptr;
    hipFunction_t head_seed_ = nullptr, head_refine_ = nullptr;
    const DenseMatrix* head_ = nullptr;
    unsigned head_vocab_ = 0;
    uint32_t* head_planes_ = nullptr;
    float* head_radius_ = nullptr;
    GreedyState* head_state_ = nullptr;
    hipFunction_t swiglu_ = nullptr, swiglu_half_ = nullptr, reduce_ = nullptr;
    std::array<hipFunction_t, 5> mad1_{};
    hipError_t status_ = hipSuccess;
    unsigned projection_batch_ = 0, moe_batch_ = 0;
    hipFunction_t i8_quant_ = nullptr, i8_wmma_ = nullptr;
    hipFunction_t i8_pack_ = nullptr, i8_packed_wmma_ = nullptr;
    hipFunction_t i8_fwht_quant_ = nullptr;
    static constexpr size_t pack_bytes = 4096u * 2048;
    std::array<const uint8_t*, 4> packed_codes_{};
    unsigned pack_slots_ = 0;
    int8_t* i8_activation_ = nullptr;
    float* i8_activation_scales_ = nullptr;
    uint64_t i8_wmma_launches_ = 0;
    float* rotate_ = nullptr;
    float* gate_up_ = nullptr;
    float* down_ = nullptr;
    hipFunction_t top_pack_ = nullptr, top_start_ = nullptr, top_score_ = nullptr;
    hipFunction_t top_seed_ = nullptr, top_kth_ = nullptr;
    uint32_t* top_planes_ = nullptr;
    float* top_radius_ = nullptr;
    size_t top_budget_ = 0;
    TopState* top_state_ = nullptr;
};

} // namespace uka::mix

namespace uka::engine_detail {

// Only a single rotated projection can consume the fused activation.
inline bool project_mix_swiglu(const DeviceTensor& w, const float* gate, const float* up,
                               float* y, unsigned tokens, unsigned rows, unsigned cols,
                               hipStream_t stream, bool prefill = false) {
    if (w.type != TensorType::MIX1) return false;
    const auto& p = *static_cast<const mix::Runtime::Projection*>(w.ptr);
    if (!p.matrix.rotated) return false;
    const mix::Runtime::SharedProjection one{&p.matrix, y, rows};
    p.runtime->project_shared(&one, 1, gate, tokens, cols, stream, prefill, up);
    return true;
}

inline void project_mix(const DeviceTensor& w, const float* x, float* y,
                        int tokens, int rows, int cols, hipStream_t stream, bool prefill = false) {
    const auto& p = *static_cast<const mix::Runtime::Projection*>(w.ptr);
    p.runtime->project(p.matrix, x, y, tokens, rows, cols, stream, prefill);
}

} // namespace uka::engine_detail
