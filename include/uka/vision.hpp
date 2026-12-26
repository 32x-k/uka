#pragma once
#include "uka/multimodal.hpp"
#include "uka/gguf.hpp"
#include "uka/quant.hpp"

#include <hip/hip_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

namespace uka {

namespace kernels {

void launch_vision_layernorm(const float* x, const float* w, const float* b, float* y, int rows, int D, float eps, hipStream_t stream);
void launch_vision_bias_add(float* y, const float* b, const float* residual, int rows, int D, hipStream_t stream);
void launch_vision_gelu_bias(const float* x, const float* b, float* y, int rows, int D_in, int D_out, hipStream_t stream);
void launch_vision_qkv_rope_attn(
    const float* qkv,        // [N, 3 * D]
    const float* qkv_bias,   // [3 * D]
    const int32_t* pos_yx,   // [N, 2] (row, col)
    float* out,              // [N, D]
    float* scratch,          // [3, N, D], owned by the encoding call
    int N, int n_heads, int head_dim, float rope_theta, hipStream_t stream);
void launch_embed_override_hc(const float* vis_embeds, float* R_hc, int dst_row_start, int n_rows, int H, int hc, hipStream_t stream);

} // namespace kernels

// Native R9700 HIP Vision Encoder for Qwen3-VL / Qwen3.8-Flash-Next mmproj (27-layer ViT + 2x2 Patch Merger)
class VisionEncoder {
public:
    static constexpr int kNumLayers      = 27;
    static constexpr int kEmbedDim       = 1152;
    static constexpr int kFfnDim         = 4304;
    static constexpr int kFfnDimPad      = 4320; // padded to multiple of 32 for UKA_Q8
    static constexpr int kNumHeads       = 16;
    static constexpr int kHeadDim        = 72;
    static constexpr int kPatchSize      = 16;
    static constexpr int kSpatialMerge   = 2;
    static constexpr int kPosGridSize    = 48;   // 48x48 = 2304
    static constexpr int kMergeDim       = 4608; // 4 * 1152
    static constexpr int kProjDim        = 2560;
    static constexpr int32_t kVisionStartId = 248053;
    static constexpr int32_t kVisionEndId   = 248054;
    static constexpr int32_t kImagePadId    = 248056;

    // GPU-weight residency states for the on-demand lifecycle:
    //   Unloaded   -> no mmproj configured (is_loaded() == false)
    //   Configured -> mmproj path set, 0 B of VRAM held (text-only requests stay here)
    //   Resident   -> ViT weights expanded on GPU, ready to encode
    enum class Residency { Unloaded, Configured, Resident };

    ~VisionEncoder();

    // On-demand loading is the default and defers all GPU
    // work: load() only validates + remembers the mmproj path (Configured, 0 B
    // VRAM). The first encode_* call expands the weights via ensure_gpu_loaded()
    // and releases them again right after encoding. Explicit set_ondemand(false) selects eager loading.
    bool load(const std::string& mmproj_gguf_path, int primary_dev_id, std::string& err);
    void unload();
    bool is_loaded() const { return configured_; }
    bool gpu_resident() const { return resident_; }
    bool ondemand() const { return ondemand_; }
    void set_ondemand(bool v) { ondemand_request_ = v; }
    Residency residency() const {
        return !configured_ ? Residency::Unloaded
                            : (resident_ ? Residency::Resident : Residency::Configured);
    }

    // Expand the ViT weights onto the GPU (idempotent; no-op while resident).
    bool ensure_gpu_loaded(std::string& err);
    // Drop every GPU allocation + cached host weights (idempotent; safe with
    // nothing allocated). Keeps the mmproj configuration so the next encode
    // transparently reloads.
    void release_gpu();

    void set_image_options(mm::Options options) { image_options_ = options; }

    // Encode image from file path (PPM natively, or PNG/JPEG/WebP/BMP via ffmpeg) -> [out_n_tokens, 2560] FP32
    bool encode_image_file(const std::string& path, std::vector<float>& out_embeds, int& out_n_tokens, hipStream_t ps, std::string& err);

    // Encode image from raw in-memory bytes (e.g. decoded OpenAI base64 data URL)
    bool encode_image_bytes(const uint8_t* data, size_t len, std::vector<float>& out_embeds, int& out_n_tokens, hipStream_t ps, std::string& err);

private:
    friend struct VisionEncoderTestAccess;
    friend class QwenEncoder;
    bool encode_group(const mm::Patches& patches, int group, float* output, hipStream_t ps, std::string& err);

    // GGUF re-parse + quantize + upload of all ViT weights (mmproj_path_ must be set).
    bool load_weights_(std::string& err);
    bool encode_rgb(std::vector<uint8_t> rgb, int img_w, int img_h, std::vector<float>& out_embeds, int& out_n_tokens, hipStream_t ps, std::string& err);

    struct BlockWeights {
        float* ln1_w = nullptr;
        float* ln1_b = nullptr;
        void*  qkv_w = nullptr;      // UKA_Q8 [3456, 1152]
        float* qkv_b = nullptr;      // F32 [3456]
        void*  attn_out_w = nullptr; // UKA_Q8 [1152, 1152]
        float* attn_out_b = nullptr; // F32 [1152]
        float* ln2_w = nullptr;
        float* ln2_b = nullptr;
        void*  ffn_up_w = nullptr;   // UKA_Q8 [4304, 1152]
        float* ffn_up_b = nullptr;   // F32 [4304]
        void*  ffn_down_w = nullptr; // UKA_Q8 [1152, 4320] (K padded +16 zeros)
        float* ffn_down_b = nullptr; // F32 [1152]
    };

    mm::Options image_options_;
    bool configured_ = false;      // mmproj path known (vision requests accepted)
    bool resident_   = false;      // ViT weights expanded on GPU
    bool ondemand_   = false;      // active mode (request flag || UKA_VISION_ONDEMAND)
    bool ondemand_request_ = true;
    std::string mmproj_path_;
    int primary_dev_id_ = 0;
    float ln_eps_ = 1e-6f;
    float rope_theta_ = 10000.0f;

    // Host patch & position embeddings (CPU pre-extract + bilinear interp -> upload [N_patches, 1152] once!)
    std::vector<float> patch_w_;  // [1152, 768] = w0 + w1 summed for still images
    std::vector<float> temporal_w_; // separate frame weights, [2, 1152, 768]
    std::vector<float> patch_b_;  // [1152]
    std::vector<float> pos_emb_;  // [2304, 1152]

    // GPU weights on R9700 VRAM (~450 MiB UKA_Q8)
    BlockWeights blocks_[kNumLayers];
    float* post_ln_w_ = nullptr; // [1152]
    float* post_ln_b_ = nullptr; // [1152]
    void*  mm0_w_     = nullptr; // UKA_Q8 [4608, 4608]
    float* mm0_b_     = nullptr; // [4608]
    void*  mm2_w_     = nullptr; // UKA_Q8 [2560, 4608]
    float* mm2_b_     = nullptr; // [2560]

    std::vector<void*> vram_allocs_;
};

// One lease per mixed prompt. The model remains configured between calls.
class QwenEncoder final : public mm::Encoder {
public:
    QwenEncoder(VisionEncoder& vision, hipStream_t stream) : vision_(vision), stream_(stream) {}
    void load() override;
    std::vector<float> encode(const mm::Patches&) override;
    void release() noexcept override;
private:
    VisionEncoder& vision_;
    hipStream_t stream_;
};

} // namespace uka
