# References & Acknowledgments

UKA implements and adapts ideas from the following papers, technical specifications, and open-source projects. If any reference is missing or inaccurate, please open an issue or pull request.

## Speculative Decoding & Tree Verification
- **Fast Inference from Transformers via Speculative Decoding** (Leviathan et al., 2023)  
  https://arxiv.org/abs/2211.17192
- **Accelerating Large Language Model Decoding with Speculative Sampling** (Chen et al., 2023)  
  https://arxiv.org/abs/2302.01318
- **SpecInfer: Accelerating Generative Large Language Model Serving with Tree-based Speculative Inference and Verification** (Miao et al., 2024)  
  https://arxiv.org/abs/2305.09781
- **Sequoia: Scalable, Robust, and Hardware-aware Speculative Decoding** (Chen et al., 2024)  
  https://arxiv.org/abs/2402.12374
- **EVICT** (Tree-budget / Expected-value Speculative Verification Control)  
  https://arxiv.org/abs/2605.00342
- **EAGLE / EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees** (Li et al., 2024)  
  https://arxiv.org/abs/2406.16858
- **Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads** (Cai et al., 2024)  
  https://arxiv.org/abs/2401.10774
- **DFlash / DFlash2** (Diffusion/Block-Draft Speculative Decoding for Qwen3.5 / Qwen4)  
  - https://huggingface.co/z-lab
  - Japanese/CJK/Code DFlash2 base checkpoint: https://huggingface.co/san-digital/Qwen3.8-Flash-Next-DFlash2

## Model Architectures (Hybrid Attention / Linear Attention / MoE / RoPE)
- **Gated Delta Networks: Improving Mamba2 with Delta Rule** (Yang et al., 2024) — GDN (Gated DeltaNet)  
  https://arxiv.org/abs/2412.06464
- **RoFormer: Enhanced Transformer with Rotary Position Embedding** (Su et al., 2021) — RoPE  
  https://arxiv.org/abs/2104.09864
- **FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning** (Dao, 2023)  
  https://arxiv.org/abs/2307.08691
- **Qwen Technical Reports** (Qwen Team, Alibaba)  
  https://arxiv.org/abs/2412.15115

## GPU Kernel Design References
- **TensorFold** — R9700 EXL3 HIP kernel design reference for the fused multi-row
  router score + top-K handoff adapted in `src/kernels/qwen4_ops.hip`.
  - Upstream base: https://github.com/ashhart/TensorFold (commit `c05d9ff3b879b94d2c7c0d35967b5b1536eeb7e0`)
  - Patch repository: https://github.com/jayleaton/qwen4-35b-a3b-tensorfold
    (R9700 HIP patches 0005/0006/0007 by Jay Leaton, adding
    `zig/kernels/hip/exl3/router16.hpp` and `zig/kernels/hip/exl3/router_select.hpp`)

## Quantization & Weight Formats
- **QTIP / EXL3 (Trellis Quantization)** — ExLlamaV3  
  - QTIP: Quantization with Trellises and Incoherence Processing (Tseng et al., 2024): https://arxiv.org/abs/2406.11235
  - ExLlamaV3: https://github.com/turboderp-org/exllamav3
- **GGUF / k-quants (`llama.cpp`)**  
  https://github.com/ggml-org/llama.cpp

## Native AMD GPU Runtime (KFD / PM4 / SDMA / HSACO)
- **LLVM AMDGPU User Guide (Code Object V5 / HSACO ABI)**  
  https://llvm.org/docs/AMDGPUUsage.html
- **Linux AMDKFD UAPI**  
  https://github.com/torvalds/linux/blob/master/include/uapi/linux/kfd_ioctl.h
- **tinygrad (AMD HCQ / KFD / PM4 / SDMA reference)**  
  https://github.com/tinygrad/tinygrad
- **uka-hcp (Heterogeneous GPU Control Plane)** — Inspired by Shelf's GPU-MCU (kusuriya-labs)  
  https://github.com/kusuriya-labs/shelf
