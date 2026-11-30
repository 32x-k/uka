#pragma once
// DFly2 GPU student forward — device staging + driver (P6).
//
// Stages the loaded checkpoint on-device as fp32 (lossless for the F16/BF16
// sources the loader mmaps, and value-identical to what the host reference
// computes from them), then runs launch_dfly2_student_forward per draft
// block. The paired-layer context K/V is shared zero-copy: ctx views point
// directly into the engine's committed k_cache_/v_cache_ rows — the same
// bytes the teacher export serializes, so GPU and host see identical context.
// INT8 caches are dequantized with the export path and staged as FP16.
//
// GPU execution is compile-verified but not yet exercised on device; the CPU
// reference in dfly2_draft.cpp remains the default forward.

#include "uka/dfly2_kernels.hpp"
#include "uka/dfly2_loader.hpp"
#include "uka/dfly2_qsa.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace uka {

// Device-resident checkpoint + forward workspace.
struct Dfly2GpuState {
    kernels::Dfly2DevWeights w{};
    kernels::Dfly2DevScratch s{};
    int32_t* d_pos_[8] = {};         // per-pair expanded ctx positions
    int      pos_cap_ = 0;           // allocated ints per pair
    std::vector<float*> allocs;      // owned fp32 buffers (weights + scratch)
    std::vector<void*>  misc;        // owned non-fp32 buffers
    __half* staged_kv = nullptr;
    size_t staged_kv_capacity = 0;
    bool staged = false;
};

// Uploads every tensor the forward consumes as fp32 device buffers and
// allocates the block workspace sized to cfg.block_size.
bool dfly2_gpu_stage(const Dfly2Checkpoint& ck, Dfly2GpuState& st, std::string& err);
void dfly2_gpu_release(Dfly2GpuState& st);

// One paired layer's device context: committed KV view + the expanded
// (sparse tiles UNION forced local window) position list on device.
struct Dfly2GpuPairCtx {
    const __half* k = nullptr;      // [n_kv, seq_cap, hd] committed fp16
    const __half* v = nullptr;
    int64_t head_stride = 0;
    int64_t seq_stride  = 0;
    int     len = 0;
    const int32_t* pos = nullptr;   // expanded positions [n_pos]
    int n_pos = 0;
};

// Runs the GPU draft block. Downloads n_slots argmax tokens + probs to the
// host vectors. ctx[i] pairs to student layer i (same ordering as
// Dfly2DraftContext); all views must be valid for cfg.n_paired_layers.
bool dfly2_gpu_forward(Dfly2GpuState& st, const Dfly2Config& cfg,
                       const Dfly2GpuPairCtx* ctx, int n_pairs,
                       int32_t anchor_tok, int anchor_pos,
                       const float* anchor_hidden_dev, const float* taps_dev,
                       std::vector<int32_t>& out_tokens,
                       std::vector<float>& out_probs,
                       std::string& err, hipStream_t ps,
                       std::vector<float>* out_logits = nullptr);

// Upload export-compatible dequantized FP16 KV, laid out [pair, K/V, head, row, dim].
bool dfly2_gpu_stage_kv(Dfly2GpuState& st, const uint16_t* host, size_t elements,
                        std::string& err);

} // namespace uka
