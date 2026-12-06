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

## 4. Model & Quantization Format Compatibility
- **GGUF / llama.cpp**: GGUF container format and quantization block layouts (`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `Q8_0`).
  - Source: https://github.com/ggml-org/llama.cpp (MIT License)
- **ExLlamaV3 (EXL3)**: EXL3 trellis quantization format and safetensors/NG8 layout compatibility.
  - Source: https://github.com/turboderp-org/exllamav3 (MIT License)

---

If any attribution is missing or inaccurate, please open an issue or pull request.
