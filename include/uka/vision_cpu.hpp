#pragma once
#include "uka/multimodal.hpp"
#include <memory>

namespace uka::mm {
// Overlay FP32 vision rows after the language embedding lookup. Returns
// the matching logical positions, including text around visual ranges.
std::span<const Position3D> inject_cpu(const Prompt &, int offset, int width, std::span<float> embeddings);

// Split-half M-RoPE for a single Q/K head. The model supplies the rotary
// frequency table and maps each frequency to time (0), height (1) or width (2).
void rotate_cpu(std::span<float> head, Position3D position, std::span<const float> frequencies,
                std::span<const uint8_t> axes);

// Scalar FP32 reference for the raster-order towers. The loader supplies
// dequantized matrices [out,in], with Q/K in split-half rotary layout.
struct Linear {
    int out = 0;
    std::vector<float> weight, bias;
    // Alternative to weight for original BF16 checkpoints. Each coefficient
    // is widened exactly before FP32 multiplication.
    std::vector<uint16_t> bf16{};
};
struct Norm {
    std::vector<float> scale, bias;
};
struct Block {
    Norm attention, ffn;
    Linear q, k, v, output, up, gate, down;
    int window = 0; // patch units; zero for full attention
};
struct Tower {
    Model model;
    int heads;
    float theta = 10000, epsilon = 1e-5f;
    Linear patch;
    Norm pre, post;
    std::vector<Block> layers;
    int position_side = 0;
    std::vector<float> positions;
    Linear merger, fc1, fc2, projection;
};
class CpuEncoder final : public Encoder {
  public:
    using Loader = std::function<std::unique_ptr<Tower>()>;
    explicit CpuEncoder(Loader loader) : loader_(std::move(loader)) {}
    void load() override;
    void release() noexcept override { weights_.reset(); }
    std::vector<float> encode(const Patches &) override;

  private:
    Loader loader_;
    std::unique_ptr<Tower> weights_;
};
} // namespace uka::mm
