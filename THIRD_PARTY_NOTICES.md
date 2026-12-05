# Third-party notices

## tinygrad

The native GPU runtime P0 audit uses [tinygrad at `ba6bda71d534b8bd4c9073e15b68d39a47eb2379`](https://github.com/tinygrad/tinygrad/tree/ba6bda71d534b8bd4c9073e15b68d39a47eb2379) as a design reference. The repository notice is **Copyright (c) 2024, the tiny corp**. Its MIT license is reproduced in [LICENSES/tinygrad-MIT.txt](LICENSES/tinygrad-MIT.txt).

The [file-by-file provenance manifest](docs/third_party/tinygrad.yaml) records the upstream paths, notices, generator inputs and local destinations. P0 imports the license text only. The probe uses the build host's Linux KFD UAPI header. Its source has no tinygrad code or runtime dependency.

The generated bindings have their own provenance. KFD and AMDGPU DRM headers retain their file-specific copyright notices. The ROCK PM4 input `kfd_pm4_headers_ai.h` carries a dual-license SPDX notice, the imported SDMA register header carries the NCSA license, and the LLVM descriptor header carries Apache-2.0 with the LLVM exception. Consult each input record before copying or translating generated material and retain the applicable notices with any future import. Unverified inputs are pending further provenance review.

The AM direct-driver sources were reviewed for P0. Their use is deferred to P6.
