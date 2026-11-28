#pragma once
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
    int N, int n_heads, int head_dim, float rope_theta, hipStream_t stream);
void launch_embed_override_hc(const float* vis_embeds, float* R_hc, int dst_row_start, int n_rows, int H, int hc, hipStream_t stream);

} // namespace kernels

struct VisionInjection {
    int start_pos = 0;               // token offset in prompt_ids where <|image_pad|> starts
    int n_tokens  = 0;               // number of merged visual tokens
    std::vector<float> embeds;       // [n_tokens * 2560] FP32
};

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

    ~VisionEncoder();

    bool load(const std::string& mmproj_gguf_path, int primary_dev_id, std::string& err);
    void unload();
    bool is_loaded() const { return loaded_; }

    // Encode image from file path (PPM natively, or PNG/JPEG/WebP/BMP via ffmpeg) -> [out_n_tokens, 2560] FP32
    bool encode_image_file(const std::string& path, std::vector<float>& out_embeds, int& out_n_tokens, hipStream_t ps, std::string& err);

    // Encode image from raw in-memory bytes (e.g. decoded OpenAI base64 data URL)
    bool encode_image_bytes(const uint8_t* data, size_t len, std::vector<float>& out_embeds, int& out_n_tokens, hipStream_t ps, std::string& err);

private:
    bool encode_rgb(const uint8_t* rgb, int img_w, int img_h, std::vector<float>& out_embeds, int& out_n_tokens, hipStream_t ps, std::string& err);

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

    bool loaded_ = false;
    int primary_dev_id_ = 0;
    float ln_eps_ = 1e-6f;
    float rope_theta_ = 10000.0f;

    // Host patch & position embeddings (CPU pre-extract + bilinear interp -> upload [N_patches, 1152] once!)
    std::vector<float> patch_w_;  // [1152, 768] = w0 + w1 summed for still images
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

} // namespace uka
