# Third-Party Licenses and Attributions

UKA is licensed under the Apache License 2.0 (see [LICENSE](LICENSE)).

The following external projects, ABI specifications, and reference implementations were consulted or referenced in parts of UKA. Their respective licenses and copyrights remain with their original authors:

## 1. Linux Kernel UAPI (`kfd_ioctl.h`)
- **Usage**: Authoritative ABI definitions for AMDKFD ioctl structures and constants in `src/runtime/amd/abi/`.
- **Source**: https://github.com/torvalds/linux/blob/master/include/uapi/linux/kfd_ioctl.h
- **License**: MIT, as stated in the file's AMD copyright and permission notice. UKA includes the system header.

## 2. tinygrad (AMD HCQ / KFD / PM4 / SDMA reference)
- **Usage**: Execution-flow and hardware-queue reference (`tinygrad@ba6bda71`) for `src/runtime/amd/`. The scalar ring index from `amd_push` is adapted in `src/runtime/amd/ref/ring.hpp` with its MIT notice.
- **Source**: https://github.com/tinygrad/tinygrad
- **License**: MIT License.

## 3. AMD Mesa / ROCm / LLVM AMDGPU ABI
- **Usage**: PM4 / SDMA packet encodings, RDNA3/RDNA4 register definitions, and AMDGPU Code Object V5 (HSACO) ABI specifications.
- **Sources**:
  - https://llvm.org/docs/AMDGPUUsage.html (Apache-2.0 WITH LLVM-exception)
  - https://github.com/ROCm/rocm-systems (MIT / NCSA)
  - https://gitlab.freedesktop.org/mesa/mesa (MIT)

## 4. TensorFold R9700 HIP Kernel Design
- **Usage**: Structural reference for the fused multi-row router score + top-K
  handoff in `src/kernels/qwen4_ops.hip` (last-block ticket/self-clearing fusion).
  The uka implementation is rewritten for F32 activations and uka's exact
  reduction order; TensorFold int8/BF16 arithmetic is not copied.
- **Upstream base**: https://github.com/ashhart/TensorFold (commit `c05d9ff3b879b94d2c7c0d35967b5b1536eeb7e0`)
- **Patch repository**: https://github.com/jayleaton/qwen4-35b-a3b-tensorfold (R9700 HIP patches 0005/0006/0007, author Jay Leaton)
- **Referenced files (added by the R9700 patches)**: `zig/kernels/hip/exl3/router16.hpp`,
  `zig/kernels/hip/exl3/router_select.hpp`
- **License**: Apache License 2.0 (TensorFold & HIP patches) / MIT (recipe repository). Copyright remains with the original authors.

## 5. Model & Quantization Format Compatibility
- **GGUF / llama.cpp**: GGUF container format and quantization block layouts (`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `Q8_0`).
  - Source: https://github.com/ggml-org/llama.cpp (MIT License)
- **ExLlamaV3 (EXL3)**: EXL3 trellis quantization format and safetensors/NG8 layout compatibility.
  - Source: https://github.com/turboderp-org/exllamav3 (MIT License)

## 6. MIX1 v1 Format & Trellis Specification

The MIX1 v1 container loader, validator, reference decoder, 16x128
iqr_tile repacker, and Wave32 decoder kernels in uka are implemented from the specification and
reference implementation in:

- MistVVK/llm-weight-tools
- Copyright (c) 2026 MistVVK
- License: 0BSD
- https://github.com/MistVVK/llm-weight-tools

The TWX1 loader and XESTRATA_GGUF digest also follow `twindex_fit.py` and
`mix_quant/quantize_pack.py`. The external PLE loader follows the Q8_0 GGUF
layout written by `mix_quant/ple_export.py`.

---

If any attribution is missing or inaccurate, please open an issue or pull request.
