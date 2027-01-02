cmake_minimum_required(VERSION 3.24)
project(uka LANGUAGES CXX)

function(uka_add_test name label)
    set(work_dir "${CMAKE_BINARY_DIR}/ctest-work/${name}")
    file(MAKE_DIRECTORY "${work_dir}")
    add_test(NAME "${name}" COMMAND ${ARGN} WORKING_DIRECTORY "${work_dir}")
    set_tests_properties("${name}" PROPERTIES
        LABELS "${label}"
        ENVIRONMENT "TMPDIR=${work_dir};PYTHONDONTWRITEBYTECODE=1")
    if(label MATCHES "^gpu-")
        set_tests_properties("${name}" PROPERTIES RESOURCE_LOCK gpu)
    endif()
endfunction()

option(UKA_NATIVE_AMD_ONLY "Build the standalone native AMD runtime and tests" OFF)
if(UKA_NATIVE_AMD_ONLY)
    add_library(uka_native_amd STATIC src/runtime/amd/native.cpp src/runtime/amd/hsaco.cpp src/runtime/amd/hsaco_audit.cpp)
    find_library(UKA_LLVM_LIBRARY LLVM REQUIRED)
    target_link_libraries(uka_native_amd PRIVATE ${UKA_LLVM_LIBRARY})
    target_include_directories(uka_native_amd PUBLIC src/runtime/amd include)
    target_compile_features(uka_native_amd PUBLIC cxx_std_23)
    target_compile_options(uka_native_amd PRIVATE -Wall -Wextra -Werror)
    add_executable(uka-native-runtime-test tools/native_runtime_test.cpp)
    target_link_libraries(uka-native-runtime-test PRIVATE uka_native_amd)
    enable_testing()
    uka_add_test(native-runtime native-isolated uka-native-runtime-test)
    add_executable(uka-native-abi-test tools/native_amd_abi_test.cpp)
    target_include_directories(uka-native-abi-test PRIVATE src)
    target_link_libraries(uka-native-abi-test PRIVATE uka_native_amd)
    target_compile_options(uka-native-abi-test PRIVATE -Wall -Wextra -Werror)
    uka_add_test(native-amd-abi native-isolated uka-native-abi-test)

    find_program(UKA_NATIVE_BASH bash REQUIRED)
    find_program(UKA_NATIVE_HIPCC hipcc HINTS /opt/rocm/bin REQUIRED)
    find_program(UKA_NATIVE_OFFLOAD_BUNDLER clang-offload-bundler
                 HINTS /opt/rocm/lib/llvm/bin /opt/rocm/llvm/bin REQUIRED)
    set(UKA_NATIVE_P4_HSACO_DIR "${CMAKE_BINARY_DIR}/p4-hsaco" CACHE PATH
        "Directory for standalone gfx1201/gfx1151 production HSACO artifacts")
    set(UKA_NATIVE_P4_HSACO_JOBS 4 CACHE STRING
        "Parallel HIP device compile jobs used for native HSACO generation")
    file(GLOB UKA_NATIVE_P4_KERNEL_SOURCES CONFIGURE_DEPENDS src/kernels/*.hip)
    file(GLOB UKA_NATIVE_P4_KERNEL_HEADERS CONFIGURE_DEPENDS include/uka/*.hpp src/kernels/*.cuh)
    set(UKA_NATIVE_P4_MANIFEST "${UKA_NATIVE_P4_HSACO_DIR}/manifest.tsv")
    set(UKA_NATIVE_P4_AUDIT_JSON "${UKA_NATIVE_P4_HSACO_DIR}/hsaco_audit.json")
    add_executable(uka-native-hsaco-audit tools/native_hsaco_audit.cpp)
    target_link_libraries(uka-native-hsaco-audit PRIVATE uka_native_amd)
    target_compile_options(uka-native-hsaco-audit PRIVATE -Wall -Wextra -Werror)
    add_custom_command(
        OUTPUT "${UKA_NATIVE_P4_MANIFEST}" "${UKA_NATIVE_P4_AUDIT_JSON}"
        COMMAND ${CMAKE_COMMAND} -E env
                "HIPCC=${UKA_NATIVE_HIPCC}"
                "CLANG_OFFLOAD_BUNDLER=${UKA_NATIVE_OFFLOAD_BUNDLER}"
                "${UKA_NATIVE_BASH}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/build_p4_hsaco.sh"
                "${UKA_NATIVE_P4_HSACO_DIR}" "${UKA_NATIVE_P4_HSACO_JOBS}"
        COMMAND uka-native-hsaco-audit --json "${UKA_NATIVE_P4_AUDIT_JSON}"
                "${UKA_NATIVE_P4_MANIFEST}"
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        DEPENDS uka-native-hsaco-audit tools/build_p4_hsaco.sh
                ${UKA_NATIVE_P4_KERNEL_SOURCES} ${UKA_NATIVE_P4_KERNEL_HEADERS}
        VERBATIM)
    add_custom_target(uka-native-p4-hsaco ALL
                      DEPENDS "${UKA_NATIVE_P4_MANIFEST}" "${UKA_NATIVE_P4_AUDIT_JSON}")
    add_custom_target(uka-native-p4-hsaco-audit ALL)
    add_dependencies(uka-native-p4-hsaco-audit uka-native-p4-hsaco)
    uka_add_test(native-hsaco-audit native-isolated uka-native-hsaco-audit
                 --json hsaco_audit.json "${UKA_NATIVE_P4_MANIFEST}")

    add_executable(uka-native-kernel-layout-test tools/native_kernel_layout_test.cpp)
    target_link_libraries(uka-native-kernel-layout-test PRIVATE uka_native_amd)
    target_compile_options(uka-native-kernel-layout-test PRIVATE -Wall -Wextra -Werror)
    add_dependencies(uka-native-kernel-layout-test uka-native-p4-hsaco uka-native-p4-hsaco-audit)
    uka_add_test(native-kernel-layout native-isolated uka-native-kernel-layout-test
                 "${UKA_NATIVE_P4_MANIFEST}")
    add_executable(uka-native-hsaco-relocation-test tools/native_hsaco_relocation_test.cpp)
    target_link_libraries(uka-native-hsaco-relocation-test PRIVATE uka_native_amd)
    target_compile_options(uka-native-hsaco-relocation-test PRIVATE -Wall -Wextra -Werror)
    add_dependencies(uka-native-hsaco-relocation-test uka-native-p4-hsaco)
    uka_add_test(native-hsaco-relocation native-isolated uka-native-hsaco-relocation-test
                 "${UKA_NATIVE_P4_MANIFEST}")
    find_package(OpenSSL REQUIRED COMPONENTS Crypto)
    add_executable(uka-native-kernel-parity tools/native_kernel_parity.cpp)
    target_link_libraries(uka-native-kernel-parity PRIVATE uka_native_amd OpenSSL::Crypto)
    add_executable(uka-native-smoke tools/native_smoke.cpp)
    target_link_libraries(uka-native-smoke PRIVATE uka_native_amd)
    add_executable(uka-native-p1c-stress tools/native_p1c_stress.cpp)
    target_link_libraries(uka-native-p1c-stress PRIVATE uka_native_amd)
    target_compile_options(uka-native-p1c-stress PRIVATE -Wall -Wextra -Werror)
    uka_add_test(native-p1c-cpu native-isolated uka-native-p1c-stress --self-test)
    add_executable(uka-native-p2-hcq-test tools/native_p2_hcq_test.cpp)
    target_link_libraries(uka-native-p2-hcq-test PRIVATE uka_native_amd)
    target_compile_options(uka-native-p2-hcq-test PRIVATE -Wall -Wextra -Werror)
    uka_add_test(native-p2-hcq-cpu native-isolated uka-native-p2-hcq-test)
    add_executable(uka-native-p2-hcq-bench tools/native_p2_hcq_bench.cpp)
    target_link_libraries(uka-native-p2-hcq-bench PRIVATE uka_native_amd OpenSSL::Crypto)
    target_compile_options(uka-native-p2-hcq-bench PRIVATE -Wall -Wextra -Werror)
    uka_add_test(native-p2-hcq-bench-cpu native-isolated uka-native-p2-hcq-bench --self-test)
    add_executable(uka-native-p3-sdma-test tools/native_p3_sdma_test.cpp)
    target_link_libraries(uka-native-p3-sdma-test PRIVATE uka_native_amd)
    target_compile_options(uka-native-p3-sdma-test PRIVATE -Wall -Wextra -Werror)
    uka_add_test(native-p3-sdma-cpu native-isolated uka-native-p3-sdma-test)
    add_executable(uka-native-p3-sdma-bench tools/native_p3_sdma_bench.cpp)
    target_link_libraries(uka-native-p3-sdma-bench PRIVATE uka_native_amd OpenSSL::Crypto)
    target_compile_options(uka-native-p3-sdma-bench PRIVATE -Wall -Wextra -Werror)
    uka_add_test(native-p3-sdma-bench-cpu native-isolated uka-native-p3-sdma-bench --self-test)
    get_property(native_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
    set(native_artifacts "")
    foreach(target IN LISTS native_targets)
        get_target_property(type "${target}" TYPE)
        if(type MATCHES "^(EXECUTABLE|STATIC_LIBRARY|SHARED_LIBRARY|MODULE_LIBRARY)$")
            string(APPEND native_artifacts "${type}\t$<TARGET_FILE:${target}>\n")
        endif()
    endforeach()
    set(native_artifact_manifest "${CMAKE_CURRENT_BINARY_DIR}/native-artifacts-$<CONFIG>.tsv")
    file(GENERATE OUTPUT "${native_artifact_manifest}" CONTENT "${native_artifacts}")
    uka_add_test(native-dependency-audit native-isolated ${CMAKE_COMMAND}
                 "-DMANIFEST=${native_artifact_manifest}"
                 -P ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_native_dependencies.cmake)
    return()
endif()

option(UKA_KFD_PROBE_ONLY "Build only the standalone Linux KFD probe" OFF)
if(UKA_KFD_PROBE_ONLY)
    if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
        message(FATAL_ERROR "The KFD probe requires Linux")
    endif()
    add_executable(uka-kfd-probe tools/kfd_probe.cpp)
    set_target_properties(uka-kfd-probe PROPERTIES
        CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
    target_compile_options(uka-kfd-probe PRIVATE -Wall -Wextra -Werror)
    return()
endif()

find_package(OpenSSL REQUIRED COMPONENTS Crypto)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(uka_rope STATIC src/rope.cpp)
target_include_directories(uka_rope PUBLIC include)
target_compile_options(uka_rope PRIVATE -Wall -Wextra -Werror)
target_link_libraries(uka_rope PRIVATE json-c)

add_library(uka_gguf_index STATIC src/gguf_index.cpp)
target_include_directories(uka_gguf_index PUBLIC include)
target_compile_options(uka_gguf_index PRIVATE -Wall -Wextra -Werror)

add_library(uka_ple_q8 STATIC src/ple_q8_loader.cpp)
target_include_directories(uka_ple_q8 PUBLIC include)
target_link_libraries(uka_ple_q8 PRIVATE uka_gguf_index)
target_compile_options(uka_ple_q8 PRIVATE -O3 -Wall -Wextra -Werror -fno-fast-math)

# Standalone CPU exporter: the same host dequantization used for shared heads.
add_executable(uka-dfly2-target-init tools/dfly2_target_init.cpp src/gguf.cpp src/dfly2_export.cpp)
target_include_directories(uka-dfly2-target-init PRIVATE include)
target_link_libraries(uka-dfly2-target-init PRIVATE json-c OpenSSL::Crypto uka_gguf_index uka_rope)

add_library(uka_mix STATIC
    src/mix/mix_reader.cpp
    src/mix/mix_ref_decode.cpp
    src/mix/mix_tile_repack.cpp
    src/twx_loader.cpp)
target_include_directories(uka_mix PUBLIC include)
target_compile_options(uka_mix PRIVATE -O3 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off)
target_link_libraries(uka_mix PUBLIC pthread)

add_library(uka_ple_ng8 STATIC src/ple_ng8.cpp)
target_include_directories(uka_ple_ng8 PUBLIC include)
target_compile_options(uka_ple_ng8 PRIVATE -Wall -Wextra -Werror -ffp-contract=off)
target_link_libraries(uka_ple_ng8 PRIVATE json-c pthread)

# Target exclusively this machine:
#   Device 0: AMD Radeon AI PRO R9700 (Navi 48 / RDNA 4, gfx1201, 32 GiB GDDR6, OCuLink 7.2 GB/s)
#   Device 1: AMD Radeon 8060S (Strix Halo / RDNA 3.5, gfx1151, 96 GiB UMA)
#   Host CPU: AMD Ryzen AI Max+ 395 (Zen 5, AVX-512)
set(UKA_HIP_ARCHS "gfx1201;gfx1151" CACHE STRING "HIP target architectures")
option(UKA_RDNA4_NT_WEIGHTS "Use gfx1201 non-temporal loads for EXL3 weight tiles" ON)
option(UKA_RDNA4_NT_QSA_KV "Use gfx1201 non-temporal loads for long QSA KV scans" ON)
option(UKA_DISABLE_MACHINE_SINK "Disable LLVM machine sinking in EXL3/prefill HIP kernels" OFF)

set(HIP_ARCH_FLAGS "")
foreach(arch ${UKA_HIP_ARCHS})
    list(APPEND HIP_ARCH_FLAGS "--offload-arch=${arch}")
endforeach()

add_executable(uka-hip-kernel-ref tools/hip_kernel_ref.cpp)
target_link_libraries(uka-hip-kernel-ref PRIVATE amdhip64)
target_compile_options(uka-hip-kernel-ref PRIVATE -Wall -Wextra -Werror)

add_executable(uka-hip-p2-ref-bench tools/hip_p2_ref_bench.cpp)
target_link_libraries(uka-hip-p2-ref-bench PRIVATE amdhip64 OpenSSL::Crypto)
target_compile_options(uka-hip-p2-ref-bench PRIVATE -Wall -Wextra -Werror)

add_executable(uka-hip-p3-ref-bench tools/hip_p3_ref_bench.cpp)
target_link_libraries(uka-hip-p3-ref-bench PRIVATE amdhip64 OpenSSL::Crypto)
target_compile_options(uka-hip-p3-ref-bench PRIVATE -Wall -Wextra -Werror ${HIP_ARCH_FLAGS})

set(UKA_COMMON_FLAGS
    -O3
    -march=native
    -Wall
    -Wextra
    -Wno-unused-parameter
    -Wno-unused-result
    -Wno-unused-value
    -fno-exceptions
    ${HIP_ARCH_FLAGS}
)

# Core library (host + HIP kernels compiled directly with hipcc)
set(UKA_HIP_SOURCES
    src/kernels/exl3_ops.hip
    src/kernels/gemv_q.hip
    src/kernels/lmhead_fused.hip
    src/kernels/splitk_attn.hip
    src/kernels/qwen4_ops.hip
    src/kernels/treewy_gdn_ops.hip
    src/kernels/tree_qsa_ple_ops.hip
    src/kernels/prefill_ops.hip
    src/kernels/mtp_ops.hip
    src/kernels/dflash2_ops.hip
    src/kernels/dfly2_qsa_ops.hip
    src/kernels/hybridspec_ops.hip
    src/kernels/vision_ops.hip
    src/kernels/native_runtime_ops.hip
)
set_source_files_properties(${UKA_HIP_SOURCES} PROPERTIES LANGUAGE CXX)

# Translate media parser / encoder errors to the engine's bool + error API.
set_property(SOURCE src/vision.cpp APPEND PROPERTY COMPILE_OPTIONS -fexceptions)
# Failed filesystem probes or worker creation must not abort optional read-ahead.
set_property(SOURCE src/direct_reader.cpp APPEND PROPERTY COMPILE_OPTIONS -fexceptions)
add_library(uka_multimodal STATIC src/media.cpp src/image.cpp src/multimodal.cpp src/vision_cpu.cpp)
target_include_directories(uka_multimodal PUBLIC include)
target_compile_options(uka_multimodal PRIVATE -Wall -Wextra -Werror)
find_package(PNG QUIET)
if(PNG_FOUND)
    target_compile_definitions(uka_multimodal PRIVATE UKA_PNG)
    target_link_libraries(uka_multimodal PRIVATE PNG::PNG)
endif()
find_path(UKA_TURBOJPEG_INCLUDE turbojpeg.h)
find_library(UKA_TURBOJPEG turbojpeg)
if(UKA_TURBOJPEG_INCLUDE AND UKA_TURBOJPEG)
    target_compile_definitions(uka_multimodal PRIVATE UKA_TURBOJPEG)
    target_include_directories(uka_multimodal PRIVATE ${UKA_TURBOJPEG_INCLUDE})
    target_link_libraries(uka_multimodal PRIVATE ${UKA_TURBOJPEG})
endif()
set_source_files_properties(src/vision_cpu.cpp PROPERTIES COMPILE_OPTIONS "-O3;-ffp-contract=off")
add_executable(uka-multimodal-test src/multimodal_test.cpp)
target_link_libraries(uka-multimodal-test PRIVATE uka_multimodal)
target_compile_options(uka-multimodal-test PRIVATE -Wall -Wextra -Werror)

add_library(uka_core STATIC
    src/exl3.cpp
    src/gguf.cpp
    src/direct_reader.cpp
    src/tokenizer.cpp
    src/hip_runtime.cpp
    src/mtp.cpp
    src/dflash2.cpp
    src/dflash2_config.cpp
    src/dforktree.cpp
    src/sequoia_tree.cpp
    src/tree_spec.cpp
    src/targetrows_unispec.cpp
    src/suffix_tree.cpp
    src/ngram_branch.cpp
    src/dfly2_export.cpp
    src/dfly2_loader.cpp
    src/dfly2_draft.cpp
    src/dfly2_draft_gpu.cpp
    src/hybridspec.cpp
    src/vision.cpp
    src/checkpoint_disk.cpp
    src/engine.cpp
    src/engine_abc.cpp
    src/engine_load.cpp
    src/engine_kvoffload.cpp
    src/engine_mix.cpp
    src/engine_backend.cpp
    src/engine_decode.cpp
    src/engine_checkpoint.cpp
    src/engine_sampling.cpp
    src/engine_batch.cpp
    src/engine_prefill.cpp
    src/engine_verify.cpp
    src/engine_tree.cpp
    src/engine_spec.cpp
    src/engine_dfly2.cpp
    src/server.cpp
    src/translate.cpp
    ${UKA_HIP_SOURCES}
)
target_include_directories(uka_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(uka_core PRIVATE ${UKA_COMMON_FLAGS})
if(UKA_RDNA4_NT_WEIGHTS)
    target_compile_definitions(uka_core PRIVATE UKA_RDNA4_NT_WEIGHTS=1)
endif()
if(UKA_RDNA4_NT_QSA_KV)
    target_compile_definitions(uka_core PRIVATE UKA_RDNA4_NT_QSA_KV=1)
endif()
set_source_files_properties(${UKA_HIP_SOURCES} PROPERTIES COMPILE_OPTIONS "-x;hip")
if(UKA_DISABLE_MACHINE_SINK)
    set_property(SOURCE src/kernels/exl3_ops.hip src/kernels/prefill_ops.hip
        APPEND PROPERTY COMPILE_OPTIONS "-mllvm" "-disable-machine-sink")
endif()
target_link_libraries(uka_core PUBLIC pthread uka_multimodal uka_mix uka_ple_q8 PRIVATE OpenSSL::Crypto uka_ple_ng8 uka_gguf_index uka_rope)

# Main inference CLI
add_executable(uka src/main.cpp)
target_compile_options(uka PRIVATE ${UKA_COMMON_FLAGS})
target_link_libraries(uka PRIVATE uka_core)

# Native KFD/PM4 inference CLI. This deliberately reuses the production host
# objects while replacing only the HIP host runtime symbols; it must not link
# libamdhip64 because KFD grants one GPU VM per process.
find_library(UKA_LLVM_LIBRARY LLVM REQUIRED)
add_executable(uka-native
    src/main.cpp
    src/runtime/amd/native.cpp
    src/runtime/amd/hsaco.cpp
    src/runtime/amd/hsaco_audit.cpp
    src/runtime/amd/hip_shim.cpp
)
target_include_directories(uka-native PRIVATE include src/runtime/amd)
target_compile_definitions(uka-native PRIVATE UKA_NATIVE_PROCESS=1)
target_compile_features(uka-native PRIVATE cxx_std_23)
target_compile_options(uka-native PRIVATE
    -O3 -march=native -Wall -Wextra -Werror
    -Wno-unused-parameter -Wno-unused-result -Wno-unused-value)
target_link_options(uka-native PRIVATE -no-hip-rt)
target_link_libraries(uka-native PRIVATE uka_core OpenSSL::Crypto ${UKA_LLVM_LIBRARY})

# Persistent-process EVICT N=1 comparison harness (one model load per sweep)
add_executable(uka-evict-n1-bench src/evict_n1_bench.cpp)
target_compile_options(uka-evict-n1-bench PRIVATE ${UKA_COMMON_FLAGS})
target_link_libraries(uka-evict-n1-bench PRIVATE uka_core)

# Phase 0: Hardware & kernel microbenchmark
add_executable(uka-bench src/bench_main.cpp)
target_compile_options(uka-bench PRIVATE ${UKA_COMMON_FLAGS})
target_link_libraries(uka-bench PRIVATE uka_core)

# Phase 0/1: GGUF model inspector & memory placement planner
add_executable(uka-inspect src/inspect_main.cpp)
target_compile_options(uka-inspect PRIVATE ${UKA_COMMON_FLAGS})
target_link_libraries(uka-inspect PRIVATE uka_core)

target_link_libraries(uka_core PUBLIC json-c)
add_executable(uka-exl3-test src/exl3_test.cpp)
target_compile_options(uka-exl3-test PRIVATE ${UKA_COMMON_FLAGS})
target_link_libraries(uka-exl3-test PRIVATE uka_core)

# CPU-only EXL3 wave32 offline-repack round-trip and bitwise decode test.
add_executable(uka-exl3-repack-test src/exl3_repack_test.cpp src/exl3.cpp)
target_include_directories(uka-exl3-repack-test PRIVATE include)
target_compile_options(uka-exl3-repack-test PRIVATE -O3 -march=native -Wall -Wextra -Werror)
target_link_libraries(uka-exl3-repack-test PRIVATE json-c)

# Mixed-rate safetensors fixture and trellis oracle with optional GPU projection checks.
add_executable(uka-exl3-highbpw-test src/exl3_highbpw_test.cpp)
target_include_directories(uka-exl3-highbpw-test PRIVATE include)
target_compile_options(uka-exl3-highbpw-test PRIVATE -O3 -Wall -Wextra -Werror)
target_link_libraries(uka-exl3-highbpw-test PRIVATE uka_core)

# Mixed-K / mixed-codebook EXL3 MoE bit-exactness and prefill smoke test.
add_executable(uka-exl3-mixed-moe-test src/exl3_mixed_moe_test.cpp)
target_compile_options(uka-exl3-mixed-moe-test PRIVATE ${UKA_COMMON_FLAGS})
target_link_libraries(uka-exl3-mixed-moe-test PRIVATE uka_core)

# GPU token-histogram repeat-penalty sampling test (vs CPU reference)
add_executable(uka-sample-test src/gpu_hist_sample_test.cpp)
target_compile_options(uka-sample-test PRIVATE ${UKA_COMMON_FLAGS})
target_link_libraries(uka-sample-test PRIVATE uka_core)

# Fused GDN batch-verify kernels bit-exactness test (vs existing multi-kernel sequences)
add_executable(uka-gdn-verify-test src/gdn_verify_test.cpp)
target_compile_options(uka-gdn-verify-test PRIVATE ${UKA_COMMON_FLAGS})
target_link_libraries(uka-gdn-verify-test PRIVATE uka_core)

# Fused LM-Head + exact argmax vs unfused pipeline (random weights, exact ties,
# ban mask, repeat penalty) for T in {1,2,4,8} + EXL3 m in {1,4}.
add_executable(uka-lmhead-test src/lmhead_argmax_test.cpp)
target_compile_options(uka-lmhead-test PRIVATE ${UKA_COMMON_FLAGS})
target_link_libraries(uka-lmhead-test PRIVATE uka_core)

add_executable(uka-suffix-test src/suffix_tree_test.cpp src/suffix_tree.cpp)
target_include_directories(uka-suffix-test PRIVATE include)
target_compile_options(uka-suffix-test PRIVATE -O3 -Wall -Wextra)

add_executable(uka-ngram-branch-test
    src/ngram_branch_test.cpp src/ngram_branch.cpp src/dforktree.cpp src/sequoia_tree.cpp src/tree_spec.cpp)
target_include_directories(uka-ngram-branch-test PRIVATE include)
target_compile_options(uka-ngram-branch-test PRIVATE -O3 -Wall -Wextra -Werror)

# BanditSpec online speculation controller test (header-only, CPU-only)
add_executable(uka-bandit-test src/bandit_spec_test.cpp)
target_include_directories(uka-bandit-test PRIVATE include)
target_compile_options(uka-bandit-test PRIVATE -O3 -Wall -Wextra)

# Prefill dense-GEMM v5 dispatch policy boundary test (header-only, CPU-only)
add_executable(uka-prefill-gemm-policy-test src/prefill_gemm_policy_test.cpp)
target_include_directories(uka-prefill-gemm-policy-test PRIVATE include)
target_compile_options(uka-prefill-gemm-policy-test PRIVATE -O3 -Wall -Wextra -Werror)

add_executable(uka-prefill-moe-policy-test src/prefill_moe_policy_test.cpp)
target_include_directories(uka-prefill-moe-policy-test PRIVATE include)
target_compile_options(uka-prefill-moe-policy-test PRIVATE -Wall -Wextra -Werror)

# CASCADE_EP prefill microbatch env/parser, chunk boundary, generation-layout,
# and token-order invariance test (header-only, CPU-only)
add_executable(uka-prefill-cascade-test src/prefill_cascade_test.cpp)
target_include_directories(uka-prefill-cascade-test PRIVATE include)
target_compile_options(uka-prefill-cascade-test PRIVATE -O3 -Wall -Wextra -Werror)

# DForkTree core (TreeSpec + fork-aware builder + suffix PMI) CPU oracle test
add_executable(uka-dforktree-test src/dforktree_test.cpp src/dforktree.cpp src/tree_spec.cpp)
target_include_directories(uka-dforktree-test PRIVATE include)
target_compile_options(uka-dforktree-test PRIVATE -O3 -Wall -Wextra -Werror)

# Sequoia-style asymmetric depth x width tree DP CPU oracle test
add_executable(uka-sequoia-tree-test
    src/sequoia_tree_test.cpp src/sequoia_tree.cpp src/dforktree.cpp src/tree_spec.cpp)
target_include_directories(uka-sequoia-tree-test PRIVATE include)
target_compile_options(uka-sequoia-tree-test PRIVATE -O3 -Wall -Wextra -Werror)

add_executable(uka-tree-evict-n1-test
    src/tree_evict_n1_test.cpp src/dforktree.cpp src/sequoia_tree.cpp src/tree_spec.cpp src/ngram_branch.cpp)
target_include_directories(uka-tree-evict-n1-test PRIVATE include)
target_compile_options(uka-tree-evict-n1-test PRIVATE -O3 -Wall -Wextra -Werror)

# Expert-aware speculation (ExpertSet/TemporalRoutingTracker/DForkTree penalty) CPU test
add_executable(uka-expert-aware-test src/expert_aware_spec_test.cpp src/dforktree.cpp src/tree_spec.cpp)
target_include_directories(uka-expert-aware-test PRIVATE include)
target_compile_options(uka-expert-aware-test PRIVATE -O3 -Wall -Wextra -Werror)

# HybridSpec router-boundary adaptive verify (prefix prune + calibrator) CPU test
add_executable(uka-hybridspec-test src/hybridspec_test.cpp src/hybridspec.cpp)
target_include_directories(uka-hybridspec-test PRIVATE include)
target_compile_options(uka-hybridspec-test PRIVATE -O3 -Wall -Wextra -Werror)

# Single-Sequence Checkpoint Cache store test (header-only, CPU-only)
add_executable(uka-ckpt-test src/checkpoint_cache_test.cpp)
target_include_directories(uka-ckpt-test PRIVATE include)
target_compile_options(uka-ckpt-test PRIVATE -O3 -Wall -Wextra)

# Hot-expert profile path policy test (header-only hot_profile.hpp, CPU-only):
# frozen default / UKA_HOT_PROFILE override / learned-file separation and the
# --reset-profile delete guard that protects the frozen fixture + env target.
add_executable(uka-hot-profile-test src/hot_profile_test.cpp)
target_include_directories(uka-hot-profile-test PRIVATE include)
target_compile_options(uka-hot-profile-test PRIVATE -O3 -Wall -Wextra -Werror)

# DFly2 teacher-export shard writer/reader round-trip test (host-only)
add_executable(uka-dfly2-export-test src/dfly2_export_test.cpp src/dfly2_export.cpp)
target_include_directories(uka-dfly2-export-test PRIVATE include)
target_compile_options(uka-dfly2-export-test PRIVATE -O3 -Wall -Wextra)
target_compile_definitions(uka-dfly2-export-test PRIVATE
    UKA_DFLY2_READER_SCRIPT="${CMAKE_CURRENT_SOURCE_DIR}/scripts/dfly2_shard_reader.py")

# DFly2 shared_head.safetensors export test (host-only; exl3.cpp supplies the
# engine's own host dequantize reference for the EXL3 lm_head case)
add_executable(uka-shared-head-export-test
    src/dfly2_head_export_test.cpp src/dfly2_export.cpp src/exl3.cpp)
target_include_directories(uka-shared-head-export-test PRIVATE include)
target_compile_options(uka-shared-head-export-test PRIVATE -O3 -Wall -Wextra)
target_link_libraries(uka-shared-head-export-test PRIVATE json-c)

# DFly2 native drafter loader (safetensors + shared-head tie/untied +
# QSA12 sparse-attention host reference) CPU test
add_executable(uka-dfly2-loader-test src/dfly2_loader_test.cpp src/dfly2_loader.cpp)
target_include_directories(uka-dfly2-loader-test PRIVATE include)
target_compile_options(uka-dfly2-loader-test PRIVATE -O3 -Wall -Wextra -Werror)

# DFly2 host draft-forward (block-parallel student over paired-QSA KV/Index
# Share) CPU test — oracle + edge cases + end-to-end load->forward->draft
add_executable(uka-dfly2-forward-test
    src/dfly2_forward_test.cpp src/dfly2_draft.cpp src/dfly2_loader.cpp)
target_include_directories(uka-dfly2-forward-test PRIVATE include)
target_compile_options(uka-dfly2-forward-test PRIVATE -O3 -Wall -Wextra -Werror)

# GPU variant emits the same fixture plus actual student logits.
add_executable(uka-dfly2-gpu-fixture src/dfly2_forward_test.cpp)
target_compile_definitions(uka-dfly2-gpu-fixture PRIVATE DFLY2_GPU_FIXTURE)
target_compile_options(uka-dfly2-gpu-fixture PRIVATE ${UKA_COMMON_FLAGS})
target_link_libraries(uka-dfly2-gpu-fixture PRIVATE uka_core)

# DFlash2 config/safetensors metadata, causal-mask oracle, and dynamic tap mapping (CPU-only)
add_executable(uka-dflash2-config-test src/dflash2_config_test.cpp src/dflash2_config.cpp)
target_include_directories(uka-dflash2-config-test PRIVATE include)
target_compile_options(uka-dflash2-config-test PRIVATE -O3 -Wall -Wextra -Werror)

add_executable(uka-dflash-abc-plan-test src/dflash_abc_plan_test.cpp src/tree_spec.cpp src/dflash2_config.cpp)
target_include_directories(uka-dflash-abc-plan-test PRIVATE include)
target_compile_options(uka-dflash-abc-plan-test PRIVATE -O3 -Wall -Wextra -Werror)

add_executable(uka-dflash-online-retrieval-test src/dflash_online_retrieval_test.cpp)
target_include_directories(uka-dflash-online-retrieval-test PRIVATE include)
target_compile_options(uka-dflash-online-retrieval-test PRIVATE -O3 -Wall -Wextra -Werror)

# Vision on-demand lifecycle + DFlash2 Context-KV window planner test (CPU-only, no HIP calls)
add_executable(uka-vision-dflash-opt-test src/vision_dflash_opt_test.cpp)
target_compile_options(uka-vision-dflash-opt-test PRIVATE ${UKA_COMMON_FLAGS})
target_link_libraries(uka-vision-dflash-opt-test PRIVATE uka_core)

add_executable(uka-treewy-gdn-test src/treewy_gdn_test.cpp)
target_compile_options(uka-treewy-gdn-test PRIVATE ${UKA_COMMON_FLAGS})
target_link_libraries(uka-treewy-gdn-test PRIVATE uka_core)

# TreeSpec ancestor-path PLE + QSA tree-verify kernels vs serial CPU oracle
add_executable(uka-tree-qsa-ple-test src/tree_qsa_ple_test.cpp src/tree_spec.cpp)
target_compile_options(uka-tree-qsa-ple-test PRIVATE ${UKA_COMMON_FLAGS})
target_link_libraries(uka-tree-qsa-ple-test PRIVATE uka_core)

add_executable(uka-qsa-batched-idxselect-test src/qsa_batched_idxselect_test.cpp)
target_compile_options(uka-qsa-batched-idxselect-test PRIVATE ${UKA_COMMON_FLAGS})
target_link_libraries(uka-qsa-batched-idxselect-test PRIVATE uka_core)

add_executable(uka-qsa-twindex-test src/qsa_twindex_test.cpp src/twx_loader.cpp)
target_compile_options(uka-qsa-twindex-test PRIVATE ${UKA_COMMON_FLAGS})
target_link_libraries(uka-qsa-twindex-test PRIVATE uka_core)

add_executable(uka-kv-offload-test src/kv_offload_test.cpp)
target_compile_options(uka-kv-offload-test PRIVATE ${UKA_COMMON_FLAGS})
target_link_libraries(uka-kv-offload-test PRIVATE uka_core)

# Single-pass tree-verify kernels vs sequential scratch-ring reference
add_executable(uka-grouped-routed-moe-test src/grouped_routed_moe_test.cpp)
target_compile_options(uka-grouped-routed-moe-test PRIVATE ${UKA_COMMON_FLAGS})
target_link_libraries(uka-grouped-routed-moe-test PRIVATE uka_core)

add_executable(uka-prefill-moe-wmma-k-test src/prefill_moe_wmma_k_test.cpp)
target_compile_options(uka-prefill-moe-wmma-k-test PRIVATE ${UKA_COMMON_FLAGS})
target_link_libraries(uka-prefill-moe-wmma-k-test PRIVATE uka_core)

add_executable(uka-router16-verify-test src/router16_verify_test.cpp)
target_compile_options(uka-router16-verify-test PRIVATE ${UKA_COMMON_FLAGS})
target_link_libraries(uka-router16-verify-test PRIVATE uka_core)

add_executable(uka-prefill-small-n-gemm-test src/prefill_small_n_gemm_test.cpp)
target_compile_options(uka-prefill-small-n-gemm-test PRIVATE ${UKA_COMMON_FLAGS})
target_link_libraries(uka-prefill-small-n-gemm-test PRIVATE uka_core)

add_executable(uka-tree-singlepass-test src/tree_singlepass_test.cpp)
target_compile_options(uka-tree-singlepass-test PRIVATE ${UKA_COMMON_FLAGS})
target_link_libraries(uka-tree-singlepass-test PRIVATE uka_core)

# TargetRows row-reuse + UniSpec confidence-weighted n-gram scorer CPU test
add_executable(uka-targetrows-unispec-test
    src/targetrows_unispec_test.cpp src/targetrows_unispec.cpp
    src/dforktree.cpp src/tree_spec.cpp)
target_include_directories(uka-targetrows-unispec-test PRIVATE include)
target_compile_options(uka-targetrows-unispec-test PRIVATE -O3 -Wall -Wextra -Werror)

# EXL3 Trellis GEMV roofline microbench (standalone, measurement only)
add_executable(uka-exl3-roofline src/exl3_roofline.cpp)
target_compile_options(uka-exl3-roofline PRIVATE ${UKA_COMMON_FLAGS})
target_link_libraries(uka-exl3-roofline PRIVATE uka_core)

# Draft Calibration (--draft-temp) stochastic spec-sampling Monte Carlo test
# (header-only spec_sampling.hpp, CPU-only)
add_executable(uka-structured-output-test src/structured_output_test.cpp)
target_include_directories(uka-structured-output-test PRIVATE include)
target_compile_options(uka-structured-output-test PRIVATE -O3 -Wall -Wextra -Werror -fno-fast-math)

add_executable(uka-common-sampling-test src/common_sampling_test.cpp)
target_include_directories(uka-common-sampling-test PRIVATE include)
target_compile_options(uka-common-sampling-test PRIVATE -O3 -Wall -Wextra -Werror -fno-fast-math)

add_executable(uka-draft-calib-test src/draft_calib_test.cpp)
target_include_directories(uka-draft-calib-test PRIVATE include)
target_compile_options(uka-draft-calib-test PRIVATE -O3 -Wall -Wextra -Werror)

add_executable(uka-mtp-q4-test src/mtp_q4_test.cpp)
target_link_libraries(uka-mtp-q4-test PRIVATE uka_core)
target_compile_options(uka-mtp-q4-test PRIVATE ${UKA_COMMON_FLAGS})

add_executable(uka-mtp-policy-test src/mtp_policy_test.cpp)
target_include_directories(uka-mtp-policy-test PRIVATE include)
target_compile_options(uka-mtp-policy-test PRIVATE -O3 -Wall -Wextra -Werror)

# CPU-only Q6_K scalar oracle and fused-expert type coverage test.
add_executable(uka-q6k-cpu-test src/q6k_cpu_test.cpp)
target_include_directories(uka-q6k-cpu-test PRIVATE include)
target_compile_options(uka-q6k-cpu-test PRIVATE -O3 -march=native -Wall -Wextra -Werror)

# CPU-only synthetic qwen4 pre-tokenizer / ignore_merges compatibility test.
add_executable(uka-tokenizer-qwen4-test src/tokenizer_qwen4_test.cpp src/tokenizer.cpp)
target_include_directories(uka-tokenizer-qwen4-test PRIVATE include)
target_compile_options(uka-tokenizer-qwen4-test PRIVATE -O3 -march=native -Wall -Wextra -Werror)

add_executable(uka-tokenizer-test src/tokenizer_test.cpp src/tokenizer.cpp)
target_include_directories(uka-tokenizer-test PRIVATE include)
target_compile_options(uka-tokenizer-test PRIVATE -O3 -march=native -Wall -Wextra -Werror)

add_executable(uka-tokenizer-bench src/tokenizer_bench.cpp src/tokenizer.cpp)
target_include_directories(uka-tokenizer-bench PRIVATE include)
target_compile_options(uka-tokenizer-bench PRIVATE -O3 -march=native -Wall -Wextra -Werror)

# CPU-only HTTP test fixture with real tokenization and stubbed model execution.
add_executable(uka-server-cpu-fixture
    src/server_cpu_fixture.cpp src/server.cpp src/translate.cpp src/tokenizer.cpp src/direct_reader.cpp src/checkpoint_disk.cpp
    src/hybridspec.cpp src/targetrows_unispec.cpp src/dforktree.cpp src/tree_spec.cpp src/ngram_branch.cpp)
target_compile_options(uka-server-cpu-fixture PRIVATE ${UKA_COMMON_FLAGS})
target_include_directories(uka-server-cpu-fixture PRIVATE include)
target_link_libraries(uka-server-cpu-fixture PRIVATE uka_multimodal pthread OpenSSL::Crypto uka_ple_ng8)

add_executable(uka-server-format-test src/server_format_test.cpp)
target_include_directories(uka-server-format-test PRIVATE include)
target_compile_options(uka-server-format-test PRIVATE ${UKA_COMMON_FLAGS})

# MIX1 multi-turn prefix reuse: chat branch points, deterministic prefill chunk
# planner and checkpoint store restore decisions (header-only, CPU-only).
add_executable(uka-prefill-branch-test src/prefill_branch_test.cpp)
target_include_directories(uka-prefill-branch-test PRIVATE include)
target_compile_options(uka-prefill-branch-test PRIVATE ${UKA_COMMON_FLAGS})

add_executable(uka-translate-test src/translate_test.cpp src/translate.cpp)
target_include_directories(uka-translate-test PRIVATE include)
target_compile_options(uka-translate-test PRIVATE -O3 -Wall -Wextra -Werror -fno-exceptions)

add_executable(uka-ckpt-disk-test src/checkpoint_disk_test.cpp src/checkpoint_disk.cpp)
target_include_directories(uka-ckpt-disk-test PRIVATE include)
target_compile_options(uka-ckpt-disk-test PRIVATE -O3 -Wall -Wextra -Werror)
target_link_libraries(uka-ckpt-disk-test PRIVATE OpenSSL::Crypto)

add_executable(uka-prefix-cache-cow-test src/prefix_cache_cow_test.cpp src/checkpoint_disk.cpp)
target_include_directories(uka-prefix-cache-cow-test PRIVATE include)
target_compile_options(uka-prefix-cache-cow-test PRIVATE -O3 -Wall -Wextra -Werror)
target_link_libraries(uka-prefix-cache-cow-test PRIVATE uka_rope OpenSSL::Crypto)

add_executable(uka-batch-decode-test src/batch_decode_test.cpp)
target_include_directories(uka-batch-decode-test PRIVATE include)
target_compile_options(uka-batch-decode-test PRIVATE -O3 -Wall -Wextra -Werror -UNDEBUG)

add_executable(uka-batch-bench src/batch_bench.cpp)
target_compile_options(uka-batch-bench PRIVATE ${UKA_COMMON_FLAGS})
target_link_libraries(uka-batch-bench PRIVATE uka_core)

# CPU-only qwen4exp GGUF geometry, split-shard, placement, and router oracle test.
add_executable(uka-gguf-qwen4-test
    src/gguf_qwen4_test.cpp
    src/gguf.cpp
    src/direct_reader.cpp
)
target_include_directories(uka-gguf-qwen4-test PRIVATE include)
target_compile_options(uka-gguf-qwen4-test PRIVATE -Wall -Wextra -Werror -fexceptions)
target_link_libraries(uka-gguf-qwen4-test PRIVATE OpenSSL::Crypto uka_gguf_index uka_rope)

add_executable(uka-native-amd-abi-test tools/native_amd_abi_test.cpp)
target_include_directories(uka-native-amd-abi-test PRIVATE src)

add_executable(uka-native-p2-hcq-test tools/native_p2_hcq_test.cpp)
target_include_directories(uka-native-p2-hcq-test PRIVATE src/runtime/amd)
target_compile_options(uka-native-p2-hcq-test PRIVATE -Wall -Wextra -Werror)

# P4c real-kernel HIP/native parity harness. It intentionally links HIP because
# it is a comparison harness, not a native-runtime dependency-audited binary.
find_library(UKA_P4_LLVM_LIBRARY LLVM REQUIRED)
add_executable(uka-p4-kernel-parity
    tools/native_p4_kernel_parity.cpp
    src/runtime/amd/native.cpp src/runtime/amd/hsaco.cpp src/runtime/amd/hsaco_audit.cpp)
target_include_directories(uka-p4-kernel-parity PRIVATE src/runtime/amd include)
target_compile_options(uka-p4-kernel-parity PRIVATE -Wall -Wextra -Werror)
target_link_libraries(uka-p4-kernel-parity PRIVATE amdhip64 OpenSSL::Crypto ${UKA_P4_LLVM_LIBRARY})

# R2 capability probe: can a GPU kernel initiate the next GPU kernel launch on
# this machine through public interfaces? It compiles the native KFD runtime
# directly, like the parity harness, so it stays outside the audited native
# dependency set. The CPU self test checks the packet encoding; the device
# experiment is opt-in with --hsaco.
add_executable(uka-native-r2-probe
    tools/native_r2_probe.cpp
    src/runtime/amd/native.cpp src/runtime/amd/hsaco.cpp)
target_include_directories(uka-native-r2-probe PRIVATE src/runtime/amd include)
target_compile_options(uka-native-r2-probe PRIVATE -Wall -Wextra -Werror)
target_link_libraries(uka-native-r2-probe PRIVATE OpenSSL::Crypto ${UKA_P4_LLVM_LIBRARY})
uka_add_test(uka-native-r2-probe-cpu cpu-fast uka-native-r2-probe --self-test)

# R3 prerequisite probe: HIP and the native KFD queue share one GPU VM inside
# one process, so the launch channel can work on the model's own buffers. The
# probe links both runtimes on purpose and is opt-in with --hsaco.
add_executable(uka-native-hip-interop-probe EXCLUDE_FROM_ALL
    tools/native_hip_interop_probe.cpp
    src/runtime/amd/native.cpp src/runtime/amd/hsaco.cpp)
target_include_directories(uka-native-hip-interop-probe PRIVATE src/runtime/amd include)
target_compile_options(uka-native-hip-interop-probe PRIVATE -O3 -Wall -Wextra -Werror -ffp-contract=off)
target_link_libraries(uka-native-hip-interop-probe PRIVATE amdhip64 ${UKA_P4_LLVM_LIBRARY})
find_program(UKA_R2_OFFLOAD_BUNDLER clang-offload-bundler
             HINTS /opt/rocm/lib/llvm/bin /opt/rocm/llvm/bin REQUIRED)
set(UKA_R2_HSACO_ARCHES gfx1201 gfx1151)
set(UKA_R2_HSACO_FILES "")
foreach(uka_r2_arch IN LISTS UKA_R2_HSACO_ARCHES)
    set(uka_r2_hsaco "${CMAKE_CURRENT_BINARY_DIR}/r2_dispatch_probe.${uka_r2_arch}.hsaco")
    add_custom_command(
        OUTPUT "${uka_r2_hsaco}"
        BYPRODUCTS "${uka_r2_hsaco}.bundle"
        COMMAND "${CMAKE_CXX_COMPILER}" -std=c++23 -O3 -DNDEBUG -ffp-contract=off
                -mcode-object-version=5 --offload-arch=${uka_r2_arch} --cuda-device-only
                -x hip -c "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/r2_dispatch_probe.hip"
                -o "${uka_r2_hsaco}.bundle"
        COMMAND "${UKA_R2_OFFLOAD_BUNDLER}" --type=o
                --targets=hipv4-amdgcn-amd-amdhsa--${uka_r2_arch},host-x86_64-unknown-linux-gnu-
                --input=${uka_r2_hsaco}.bundle --output=${uka_r2_hsaco} --output=/dev/null --unbundle
        DEPENDS src/kernels/r2_dispatch_probe.hip
        VERBATIM)
    list(APPEND UKA_R2_HSACO_FILES "${uka_r2_hsaco}")
endforeach()
add_custom_target(uka-r2-hsaco ALL DEPENDS ${UKA_R2_HSACO_FILES})
add_dependencies(uka-native-hip-interop-probe uka-r2-hsaco)

# GPU-timestamp validation: the exposed-stall counter must see an idle window
# the host inserts on purpose, on both the single-kernel and the batched
# publication path. The host clock cannot see it (it polls the fence word), so
# this is the check that the GPU-clock path is really measuring the GPU.
add_executable(uka-native-gpu-ts-probe
    tools/native_gpu_ts_probe.cpp
    src/runtime/amd/native.cpp src/runtime/amd/hsaco.cpp)
target_include_directories(uka-native-gpu-ts-probe PRIVATE src/runtime/amd include)
target_compile_options(uka-native-gpu-ts-probe PRIVATE -Wall -Wextra -Werror)
target_link_libraries(uka-native-gpu-ts-probe PRIVATE OpenSSL::Crypto ${UKA_P4_LLVM_LIBRARY})
add_dependencies(uka-native-gpu-ts-probe uka-r2-hsaco)
uka_add_test(uka-native-gpu-ts gpu-smoke uka-native-gpu-ts-probe
    --hsaco-dir "${CMAKE_CURRENT_BINARY_DIR}")
# The GPU-wide overlay is a merge of intervals, so it is checked exactly on
# hand-made intervals: no GPU, no clock, no noise. A model measurement depends
# on this arithmetic, and a GPU run cannot make a wrong merge obvious.
uka_add_test(uka-native-gpu-ts-merge cpu-fast uka-native-gpu-ts-probe --self-test)
set_tests_properties(uka-native-gpu-ts PROPERTIES
    SKIP_RETURN_CODE 77
    ENVIRONMENT "TMPDIR=${CMAKE_BINARY_DIR}/ctest-work/uka-native-gpu-ts;PYTHONDONTWRITEBYTECODE=1;UKA_NATIVE_GPU_TS=1")

# Kernel-boundary cost: N empty kernels in one publication, four packet shapes,
# differenced against the same shape at one kernel so the fixed cost of a
# publication cancels. It needs the GPU clock, so it is a manual tool and not a
# CTest entry; the queue surface it uses (submit_probe_ib) is diagnostic-only.
add_executable(uka-native-kernel-boundary-probe
    tools/native_kernel_boundary_probe.cpp
    src/runtime/amd/native.cpp src/runtime/amd/hsaco.cpp)
target_include_directories(uka-native-kernel-boundary-probe PRIVATE src/runtime/amd include)
target_compile_options(uka-native-kernel-boundary-probe PRIVATE -Wall -Wextra -Werror)
target_link_libraries(uka-native-kernel-boundary-probe PRIVATE OpenSSL::Crypto ${UKA_P4_LLVM_LIBRARY})
add_dependencies(uka-native-kernel-boundary-probe uka-r2-hsaco)

# N2-N4: the real DirectSink on NativeQueue/NativeSdmaQueue/NativeFence. The
# kernels are unsigned-integer probes, so a pass is bit-exact. The gate is
# opt-in and fail-closed; the CTest entry sets UKA_NATIVE_DIRECT=1, and the
# CPU self test proves the default stays off.
set(UKA_ND_HSACO_FILES "")
foreach(uka_nd_arch IN LISTS UKA_R2_HSACO_ARCHES)
    set(uka_nd_hsaco "${CMAKE_CURRENT_BINARY_DIR}/native_direct_probe.${uka_nd_arch}.hsaco")
    add_custom_command(
        OUTPUT "${uka_nd_hsaco}"
        BYPRODUCTS "${uka_nd_hsaco}.bundle"
        COMMAND "${CMAKE_CXX_COMPILER}" -std=c++23 -O3 -DNDEBUG -ffp-contract=off
                -mcode-object-version=5 --offload-arch=${uka_nd_arch} --cuda-device-only
                -x hip -c "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/native_direct_probe.hip"
                -o "${uka_nd_hsaco}.bundle"
        COMMAND "${UKA_R2_OFFLOAD_BUNDLER}" --type=o
                --targets=hipv4-amdgcn-amd-amdhsa--${uka_nd_arch},host-x86_64-unknown-linux-gnu-
                --input=${uka_nd_hsaco}.bundle --output=${uka_nd_hsaco} --output=/dev/null --unbundle
        DEPENDS src/kernels/native_direct_probe.hip
        VERBATIM)
    list(APPEND UKA_ND_HSACO_FILES "${uka_nd_hsaco}")
endforeach()
add_custom_target(uka-native-direct-hsaco ALL DEPENDS ${UKA_ND_HSACO_FILES})

add_executable(uka-native-direct-gpu-test
    tools/native_direct_gpu_test.cpp
    src/runtime/amd/native.cpp src/runtime/amd/hsaco.cpp)
target_include_directories(uka-native-direct-gpu-test PRIVATE src/runtime/amd include)
target_compile_options(uka-native-direct-gpu-test PRIVATE -Wall -Wextra -Werror)
target_link_libraries(uka-native-direct-gpu-test PRIVATE OpenSSL::Crypto ${UKA_P4_LLVM_LIBRARY})
add_dependencies(uka-native-direct-gpu-test uka-native-direct-hsaco)
uka_add_test(uka-native-direct-gpu gpu-smoke uka-native-direct-gpu-test
    --hsaco-dir "${CMAKE_CURRENT_BINARY_DIR}")
set_tests_properties(uka-native-direct-gpu PROPERTIES
    SKIP_RETURN_CODE 77
    ENVIRONMENT "TMPDIR=${CMAKE_BINARY_DIR}/ctest-work/uka-native-direct-gpu;PYTHONDONTWRITEBYTECODE=1;UKA_NATIVE_DIRECT=1")
uka_add_test(uka-native-direct-selftest cpu-fast uka-native-direct-gpu-test --self-test)

add_executable(uka-ple-ng8-test src/ple_ng8_test.cpp src/checkpoint_disk.cpp)
target_include_directories(uka-ple-ng8-test PRIVATE include)
target_compile_options(uka-ple-ng8-test PRIVATE -Wall -Wextra -Werror)
target_link_libraries(uka-ple-ng8-test PRIVATE uka_ple_ng8 json-c OpenSSL::Crypto)

add_executable(uka-mix-test src/mix/mix_test.cpp)
target_link_libraries(uka-mix-test PRIVATE uka_mix uka_ple_q8)
# hipcc adds amdhip64 to its link line. The CPU-only test has no HIP symbols.
target_link_options(uka-mix-test PRIVATE -Wl,--as-needed)
target_compile_options(uka-mix-test PRIVATE -O3 -Wall -Wextra -Werror -ffp-contract=off)

# Standalone code object shared by the HIP module and native KFD dispatch paths.
find_program(UKA_MIX_OFFLOAD_BUNDLER clang-offload-bundler
             HINTS /opt/rocm/lib/llvm/bin /opt/rocm/llvm/bin REQUIRED)
set(UKA_MIX_HSACO "${CMAKE_CURRENT_BINARY_DIR}/mix_wave32.gfx1201.hsaco")
add_custom_command(
    OUTPUT "${UKA_MIX_HSACO}"
    BYPRODUCTS "${UKA_MIX_HSACO}.bundle"
    COMMAND "${CMAKE_CXX_COMPILER}" -std=c++23 -O3 -Wall -Wextra -Werror
            -mno-wavefrontsize64 -ffp-contract=off -mcode-object-version=5
            --offload-arch=gfx1201 --cuda-device-only -x hip "-I${CMAKE_CURRENT_SOURCE_DIR}/include"
            -c "${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/mix_wave32.hip"
            -o "${UKA_MIX_HSACO}.bundle"
    COMMAND "${UKA_MIX_OFFLOAD_BUNDLER}" --type=o
            --targets=hipv4-amdgcn-amd-amdhsa--gfx1201,host-x86_64-unknown-linux-gnu-
            --input=${UKA_MIX_HSACO}.bundle --output=${UKA_MIX_HSACO} --output=/dev/null --unbundle
    DEPENDS src/kernels/mix_wave32.hip src/kernels/mix_greedy.cuh src/kernels/reduce_tile.cuh
            include/uka/mix_abi.hpp include/uka/mix_matrix.hpp
    VERBATIM)
add_custom_target(uka-mix-hsaco ALL DEPENDS "${UKA_MIX_HSACO}")
set_source_files_properties(src/engine_mix.cpp PROPERTIES
    OBJECT_DEPENDS "${UKA_MIX_HSACO}"
    COMPILE_OPTIONS "-fexceptions"
    COMPILE_DEFINITIONS "UKA_MIX_HSACO=\"${UKA_MIX_HSACO}\"")

add_executable(uka-mix-wave32-test
    src/mix/mix_wave32_test.cpp src/runtime/amd/native.cpp src/runtime/amd/hsaco.cpp)
target_include_directories(uka-mix-wave32-test PRIVATE src/runtime/amd)
target_compile_options(uka-mix-wave32-test PRIVATE -O3 -Wall -Wextra -Werror -ffp-contract=off)
target_link_libraries(uka-mix-wave32-test PRIVATE uka_mix amdhip64 ${UKA_P4_LLVM_LIBRARY})
add_dependencies(uka-mix-wave32-test uka-mix-hsaco)

add_executable(uka-mix-e2e-test src/mix/mix_e2e_test.cpp)
target_link_libraries(uka-mix-e2e-test PRIVATE uka_core)
target_compile_options(uka-mix-e2e-test PRIVATE -O3 -Wall -Wextra -Werror -Wno-unused-value -ffp-contract=off)

# Same synthetic end-to-end fixture, but with the HIP host API replaced by the
# native KFD/PM4 shim. This exercises the production MIX1 module kernels and
# graph capture path without linking libamdhip64 into the test process.
add_executable(uka-mix-e2e-native-test
    src/mix/mix_e2e_test.cpp
    src/runtime/amd/native.cpp
    src/runtime/amd/hsaco.cpp
    src/runtime/amd/hsaco_audit.cpp
    src/runtime/amd/hip_shim.cpp
)
target_sources(uka-mix-e2e-native-test PRIVATE src/mix/native_regression.cpp)
target_compile_definitions(uka-mix-e2e-native-test PRIVATE UKA_TEST_NATIVE_SHIM=1)
target_link_options(uka-mix-e2e-native-test PRIVATE
    -Wl,--wrap=hipStreamBeginCapture,--wrap=hipMemcpyAsync,--wrap=hipEventRecord,--wrap=hipEventQuery,--wrap=hipGraphLaunch,--wrap=hipStreamSynchronize)
target_include_directories(uka-mix-e2e-native-test PRIVATE include src/runtime/amd)
target_compile_features(uka-mix-e2e-native-test PRIVATE cxx_std_23)
target_compile_options(uka-mix-e2e-native-test PRIVATE
    -O3 -Wall -Wextra -Werror -Wno-unused-parameter -Wno-unused-result -Wno-unused-value -ffp-contract=off)
target_link_options(uka-mix-e2e-native-test PRIVATE -no-hip-rt)
target_link_libraries(uka-mix-e2e-native-test PRIVATE uka_core OpenSSL::Crypto ${UKA_LLVM_LIBRARY})

enable_testing()

uka_add_test(uka-mix-e2e gpu-smoke uka-mix-e2e-test)
set_tests_properties(uka-mix-e2e PROPERTIES TIMEOUT 180)
uka_add_test(uka-multimodal cpu-fast uka-multimodal-test)
uka_add_test(uka-structured-output cpu-fast uka-structured-output-test)
uka_add_test(uka-common-sampling cpu-fast uka-common-sampling-test)
uka_add_test(uka-dflash-abc-plan cpu-fast uka-dflash-abc-plan-test)
uka_add_test(uka-dflash-online-retrieval cpu-fast uka-dflash-online-retrieval-test)
uka_add_test(uka-native-offload-wait cpu-fast uka-mix-e2e-native-test --offload-wait)
uka_add_test(uka-native-capture-guards cpu-fast uka-mix-e2e-native-test --capture-guards)
uka_add_test(uka-mix-e2e-native gpu-smoke uka-mix-e2e-native-test)
set_tests_properties(uka-mix-e2e-native PROPERTIES TIMEOUT 180)
uka_add_test(uka-mix-e2e-native-nograph gpu-smoke uka-mix-e2e-native-test)
set_tests_properties(uka-mix-e2e-native-nograph PROPERTIES TIMEOUT 180 ENVIRONMENT "UKA_NO_GRAPH=1")
uka_add_test(uka-mix-wave32-check cpu-fast uka-mix-wave32-test --self-test)
uka_add_test(uka-mix-wave32-hip gpu-smoke uka-mix-wave32-test --hip "${UKA_MIX_HSACO}")
uka_add_test(uka-mix-wave32-native gpu-smoke uka-mix-wave32-test --native "${UKA_MIX_HSACO}")
set_tests_properties(uka-mix-wave32-hip uka-mix-wave32-native PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
uka_add_test(uka-mix-fast cpu-fast uka-mix-test --fast)
uka_add_test(uka-cpu-loaders cpu-fast uka-mix-test --cpu-loaders)
uka_add_test(uka-cpu-loaders-real cpu-integration uka-mix-test --cpu-loaders-real)
set_tests_properties(uka-cpu-loaders PROPERTIES TIMEOUT 30)
set_tests_properties(uka-cpu-loaders-real PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 180)
uka_add_test(uka-mix-integration cpu-integration uka-mix-test --integration)
uka_add_test(uka-mix-smoke-or-bench cpu-integration uka-mix-test --smoke-or-bench)
set_tests_properties(uka-mix-fast uka-mix-integration PROPERTIES TIMEOUT 30)
set_tests_properties(uka-mix-smoke-or-bench PROPERTIES TIMEOUT 1800)

add_executable(uka-tree-verify-test src/tree_verify_test.cpp)
target_link_libraries(uka-tree-verify-test PRIVATE uka_core)
target_compile_options(uka-tree-verify-test PRIVATE ${UKA_COMMON_FLAGS})
target_link_options(uka-tree-verify-test PRIVATE
    -Wl,--wrap=hipEventRecord,--wrap=hipEventQuery,--wrap=hipStreamWaitEvent,--wrap=hipEventSynchronize)

add_executable(uka-rope-yarn-test src/rope_yarn_test.cpp src/checkpoint_disk.cpp)
target_link_libraries(uka-rope-yarn-test PRIVATE uka_rope OpenSSL::Crypto)
target_compile_options(uka-rope-yarn-test PRIVATE -Wall -Wextra -Werror)

set(cpu_fast_tests
    uka-rope-yarn-test
    uka-bandit-test
    uka-batch-decode-test
    uka-ckpt-disk-test
    uka-prefix-cache-cow-test
    uka-ckpt-test
    uka-dfly2-forward-test
    uka-dfly2-loader-test
    uka-draft-calib-test
    uka-exl3-highbpw-test
    uka-exl3-repack-test
    uka-expert-aware-test
    uka-gguf-qwen4-test
    uka-hot-profile-test
    uka-hybridspec-test
    uka-mtp-policy-test
    uka-mtp-q4-test
    uka-native-p2-hcq-test
    uka-ngram-branch-test
    uka-prefill-cascade-test
    uka-prefill-gemm-policy-test
    uka-prefill-moe-policy-test
    uka-prefill-branch-test
    uka-q6k-cpu-test
    uka-sequoia-tree-test
    uka-server-format-test
    uka-targetrows-unispec-test
    uka-tokenizer-qwen4-test
    uka-tokenizer-test
    uka-tree-evict-n1-test
    uka-tree-verify-test
    uka-vision-dflash-opt-test)
foreach(test IN LISTS cpu_fast_tests)
    uka_add_test(${test} cpu-fast ${test})
endforeach()
uka_add_test(uka-p4-kernel-parity-selftest cpu-fast uka-p4-kernel-parity --self-test)

foreach(test IN ITEMS uka-treewy-gdn-test uka-tree-qsa-ple-test)
    uka_add_test(${test}-cpu cpu-fast ${test} --cpu-only)
    uka_add_test(${test}-gpu gpu-smoke ${test} --gpu)
endforeach()
uka_add_test(uka-qsa-batched-idxselect-test gpu-smoke uka-qsa-batched-idxselect-test)
uka_add_test(uka-mtp-q4-test-gpu gpu-smoke uka-mtp-q4-test --gpu)
uka_add_test(uka-qsa-twindex-test gpu-smoke uka-qsa-twindex-test)
uka_add_test(uka-kv-offload-selftest cpu-fast uka-kv-offload-test --self-test)
uka_add_test(uka-kv-offload-test gpu-smoke uka-kv-offload-test --gpu)

foreach(test IN ITEMS uka-sample-test uka-gdn-verify-test uka-lmhead-test
                      uka-grouped-routed-moe-test uka-prefill-moe-wmma-k-test
                      uka-tree-singlepass-test uka-router16-verify-test
                      uka-prefill-small-n-gemm-test)
    uka_add_test(${test} gpu-smoke ${test})
endforeach()
uka_add_test(uka-exl3-highbpw-test-gpu gpu-smoke uka-exl3-highbpw-test --gpu)
uka_add_test(uka-exl3-mixed-moe-test gpu-smoke uka-exl3-mixed-moe-test)
set_tests_properties(uka-exl3-mixed-moe-test PROPERTIES TIMEOUT 180)
uka_add_test(uka-exl3-test gpu-full uka-exl3-test)

# The suffix and DForkTree tests also enforce timing bounds.
foreach(test IN ITEMS uka-suffix-test uka-dforktree-test uka-dflash2-config-test
                      uka-ple-ng8-test uka-shared-head-export-test uka-translate-test)
    uka_add_test(${test} cpu-integration ${test})
endforeach()

set(UKA_TEST_TOKENIZER_GGUF "" CACHE FILEPATH "Tokenizer GGUF for optional CPU integration tests")
if(UKA_TEST_TOKENIZER_GGUF)
    get_filename_component(tokenizer_fixture "${UKA_TEST_TOKENIZER_GGUF}" ABSOLUTE)
    if(NOT EXISTS "${tokenizer_fixture}" OR IS_DIRECTORY "${tokenizer_fixture}")
        message(FATAL_ERROR "UKA_TEST_TOKENIZER_GGUF must name a readable GGUF file")
    endif()
    uka_add_test(uka-tokenizer-real-gguf cpu-integration uka-tokenizer-test "${tokenizer_fixture}")
endif()

set(UKA_TEST_SERVER_TOKENIZER_GGUF "" CACHE FILEPATH "Tokenizer GGUF for mock HTTP server CPU integration tests")
if(NOT UKA_TEST_SERVER_TOKENIZER_GGUF)
    set(UKA_TEST_SERVER_TOKENIZER_GGUF "${UKA_TEST_TOKENIZER_GGUF}")
endif()
if(UKA_TEST_SERVER_TOKENIZER_GGUF)
    get_filename_component(server_tokenizer_fixture "${UKA_TEST_SERVER_TOKENIZER_GGUF}" ABSOLUTE)
    if(NOT EXISTS "${server_tokenizer_fixture}" OR IS_DIRECTORY "${server_tokenizer_fixture}")
        message(FATAL_ERROR "UKA_TEST_SERVER_TOKENIZER_GGUF must name a readable GGUF file")
    endif()
endif()

find_package(Python3 QUIET COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    uka_add_test(signal_check cpu-fast "${Python3_EXECUTABLE}"
                 "${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_signal_check_cpu.py")
    set(python_cpu_tests
        test_dfly2_corpus_cpu
        test_dfly2_prompt_gen_cpu
        test_patch_qwen4_ja_cpu
        test_rdna4_spill_audit_cpu
        test_strict_bench_cpu
        test_uka_check_cpu)
    foreach(test IN LISTS python_cpu_tests)
        uka_add_test(${test} cpu-integration "${Python3_EXECUTABLE}"
                     "${CMAKE_CURRENT_SOURCE_DIR}/scripts/${test}.py")
    endforeach()

    execute_process(COMMAND "${Python3_EXECUTABLE}" -c "import numpy"
                    RESULT_VARIABLE numpy_status OUTPUT_QUIET ERROR_QUIET)
    if(numpy_status STREQUAL "0")
        uka_add_test(uka-dfly2-export-test cpu-integration uka-dfly2-export-test)
        set_property(TEST uka-dfly2-export-test APPEND PROPERTY ENVIRONMENT
                     "UKA_DFLY2_TEST_PYTHON=${Python3_EXECUTABLE}")
        execute_process(COMMAND "${Python3_EXECUTABLE}" -c
                        "import importlib.util; raise SystemExit(importlib.util.find_spec('torch') is None)"
                        RESULT_VARIABLE torch_status OUTPUT_QUIET ERROR_QUIET)
        if(torch_status STREQUAL "0")
            foreach(test IN ITEMS test_dfly2_train_cpu test_dfly2_colab_cpu)
                uka_add_test(${test} cpu-integration "${Python3_EXECUTABLE}"
                             "${CMAKE_CURRENT_SOURCE_DIR}/scripts/${test}.py")
            endforeach()
        endif()
    endif()

    if(UKA_TEST_SERVER_TOKENIZER_GGUF OR UKA_TEST_TOKENIZER_GGUF)
        foreach(test IN ITEMS test_server_cpu test_server_batch_cpu test_server_cache_observer_cpu test_server_tools_cpu test_translate_sidecar_cpu test_server_security_cpu test_server_sse_keepalive_cpu test_server_shutdown_cpu)
            uka_add_test(${test} cpu-integration "${Python3_EXECUTABLE}"
                         "${CMAKE_CURRENT_SOURCE_DIR}/scripts/${test}.py"
                         $<TARGET_FILE:uka-server-cpu-fixture> "${server_tokenizer_fixture}")
        endforeach()
    endif()
endif()

# Isolated Nano synthetic fixtures. No runtime/model dependencies.
set(UKA_NANO_CHUNK 256 CACHE STRING "Maximum Nano EXL3 prefill block (512 opt-in)")
add_executable(uka-nano-prefill-layout-test src/nano/prefill_layout_test.cpp
    src/nano/prefill_capacity_test.cpp)
target_include_directories(uka-nano-prefill-layout-test PRIVATE include)
target_compile_features(uka-nano-prefill-layout-test PRIVATE cxx_std_20)
target_compile_options(uka-nano-prefill-layout-test PRIVATE -Wall -Wextra -Werror)
uka_add_test(uka-nano-prefill-layout-test cpu-fast uka-nano-prefill-layout-test)

add_executable(uka-nano-test src/nano/test.cpp)
target_include_directories(uka-nano-test PRIVATE include)
target_compile_features(uka-nano-test PRIVATE cxx_std_20)
target_compile_options(uka-nano-test PRIVATE -O3 -Wall -Wextra -Werror -ffp-contract=off)
uka_add_test(uka-nano-test cpu-fast uka-nano-test)

add_executable(uka-nano-hcp-plan-test src/nano/hcp_plan_test.cpp)
target_compile_options(uka-nano-hcp-plan-test PRIVATE -Wall -Wextra -Werror -fno-fast-math)
uka_add_test(uka-nano-hcp-plan-test cpu-fast uka-nano-hcp-plan-test)

add_executable(uka-kernel-contract-test src/nano/kernel_contract_test.cpp)
target_include_directories(uka-kernel-contract-test PRIVATE include)
target_compile_options(uka-kernel-contract-test PRIVATE -Wall -Wextra -Werror -fno-fast-math)
uka_add_test(uka-kernel-contract cpu-fast uka-kernel-contract-test)
if(Python3_Interpreter_FOUND)
    uka_add_test(uka-kernel-contract-audit cpu-fast "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/scripts/kernel_contract_audit_test.py")
endif()

add_executable(uka-nano-hcp-foundation-test src/nano/hcp_foundation_test.cpp)
target_include_directories(uka-nano-hcp-foundation-test PRIVATE include)
target_compile_options(uka-nano-hcp-foundation-test PRIVATE -Wall -Wextra -Werror -fno-fast-math)
uka_add_test(uka-nano-hcp-foundation-test cpu-fast uka-nano-hcp-foundation-test)

# R1/U1: cost-based plan specialization (quantization, context, placement,
# directional link cost) and U4: control-loop suspension/occupancy shaping.
# Both are host-only and carry no model or GPU dependency.
add_executable(uka-nano-hcp-specialize-test src/nano/hcp_specialize_test.cpp)
target_compile_options(uka-nano-hcp-specialize-test PRIVATE -Wall -Wextra -Werror -fno-fast-math)
uka_add_test(uka-nano-hcp-specialize-test cpu-fast uka-nano-hcp-specialize-test)

# R1: dynamic descriptor slot planning and the immutable/partial/dynamic reuse
# contract. Host-only, so the boundary, non-collision and overflow fallback can
# be checked without a GPU.
# U1/S2: typed executable subplans. Selection, the fail-closed validation gate
# and the determinism of both are host-only, so they are checked without a GPU.
add_executable(uka-nano-hcp-exec-test src/nano/hcp_exec_test.cpp)
target_compile_options(uka-nano-hcp-exec-test PRIVATE -Wall -Wextra -Werror -fno-fast-math)
uka_add_test(uka-nano-hcp-exec-test cpu-fast uka-nano-hcp-exec-test)

add_executable(uka-native-direct-bind-test src/runtime/amd/native_direct_bind_test.cpp)
target_include_directories(uka-native-direct-bind-test PRIVATE include)
target_compile_options(uka-native-direct-bind-test PRIVATE -Wall -Wextra -Werror)
uka_add_test(uka-native-direct-bind-test cpu-fast uka-native-direct-bind-test)

add_executable(uka-native-direct-exec-test src/runtime/amd/native_direct_exec_test.cpp)
target_include_directories(uka-native-direct-exec-test PRIVATE include)
target_compile_options(uka-native-direct-exec-test PRIVATE -Wall -Wextra -Werror)
uka_add_test(uka-native-direct-exec-test cpu-fast uka-native-direct-exec-test)

add_executable(uka-nano-desc-slots-test src/nano/descriptor_slots_test.cpp)
target_compile_options(uka-nano-desc-slots-test PRIVATE -Wall -Wextra -Werror -fno-fast-math)
uka_add_test(uka-nano-desc-slots-test cpu-fast uka-nano-desc-slots-test)

add_executable(uka-nano-hcp-control-test src/nano/hcp_control_test.cpp)
target_compile_options(uka-nano-hcp-control-test PRIVATE -Wall -Wextra -Werror -fno-fast-math)
uka_add_test(uka-nano-hcp-control-test cpu-fast uka-nano-hcp-control-test)

add_executable(uka-nano-hcp-v33-test src/nano/hcp_v33_test.cpp)
target_compile_options(uka-nano-hcp-v33-test PRIVATE -Wall -Wextra -Werror -fno-fast-math)
uka_add_test(uka-nano-hcp-v33-test cpu-fast uka-nano-hcp-v33-test)

# MTP depth: the probe schedule and the depth each measured round selects. The
# policy is host-only and takes its numbers from the caller, so the choice can
# be pinned without a GPU.
add_executable(uka-nano-mtp-depth-test src/nano/mtp_depth_test.cpp)
target_compile_features(uka-nano-mtp-depth-test PRIVATE cxx_std_20)
target_compile_options(uka-nano-mtp-depth-test PRIVATE -Wall -Wextra -Werror -fno-fast-math)
uka_add_test(uka-nano-mtp-depth-test cpu-fast uka-nano-mtp-depth-test)

add_executable(uka-nano-mtp-depth-cache-test src/nano/mtp_depth_cache_test.cpp)
target_compile_features(uka-nano-mtp-depth-cache-test PRIVATE cxx_std_20)
target_compile_options(uka-nano-mtp-depth-cache-test PRIVATE -Wall -Wextra -Werror -fno-fast-math)
uka_add_test(uka-nano-mtp-depth-cache-test cpu-fast uka-nano-mtp-depth-cache-test)

# Synthetic Conditional Memory (Engram) sidecar: UTF-8 suffix bridge, Q8_0
# mmap table and the Layer 1 Stream 2 gate. No model or GPU dependency.
add_executable(uka-nano-engram-test src/nano/engram_test.cpp)
target_include_directories(uka-nano-engram-test PRIVATE include)
target_compile_features(uka-nano-engram-test PRIVATE cxx_std_20)
target_compile_options(uka-nano-engram-test PRIVATE -O3 -Wall -Wextra -Werror -ffp-contract=off)
uka_add_test(uka-nano-engram-test cpu-fast uka-nano-engram-test)

# Short-context MQA split-K: the host mirror of the softmax and the attention
# merge (src/nano/short_mqa_math.hpp). The kernels themselves need a GPU, so the
# arithmetic they share is pinned here: split boundaries, wave reductions, the
# exp values, the merge order, the single-key and top-k clamp edges, and no
# NaN/Inf for extreme logits.
add_executable(uka-nano-short-mqa-test src/nano/short_mqa_test.cpp)
target_compile_features(uka-nano-short-mqa-test PRIVATE cxx_std_20)
target_compile_options(uka-nano-short-mqa-test PRIVATE -O3 -Wall -Wextra -Werror
    -ffp-contract=off -fno-fast-math)
uka_add_test(uka-nano-short-mqa-test cpu-fast uka-nano-short-mqa-test)

# Self-sampling GVR and AttnEx streaming candidate selection: the host mirror
# of the device kernels. The exact set, tie-break order and determinism are
# pinned against the scalar reference on every shape the long-context path uses.
add_executable(uka-nano-dsa-gvr-test src/nano/dsa_gvr_test.cpp)
target_compile_features(uka-nano-dsa-gvr-test PRIVATE cxx_std_20)
target_compile_options(uka-nano-dsa-gvr-test PRIVATE -O2 -Wall -Wextra -Werror -ffp-contract=off)
uka_add_test(uka-nano-dsa-gvr-test cpu-fast uka-nano-dsa-gvr-test)

add_executable(uka-nano-dsa-dosa-test src/nano/dsa_dosa_test.cpp)
target_compile_features(uka-nano-dsa-dosa-test PRIVATE cxx_std_20)
target_compile_options(uka-nano-dsa-dosa-test PRIVATE -O2 -Wall -Wextra -Werror -ffp-contract=off)
uka_add_test(uka-nano-dsa-dosa-test cpu-fast uka-nano-dsa-dosa-test)

add_executable(uka-nano-bench EXCLUDE_FROM_ALL src/nano/bench.cpp)
target_include_directories(uka-nano-bench PRIVATE include)
target_compile_features(uka-nano-bench PRIVATE cxx_std_20)
target_compile_options(uka-nano-bench PRIVATE -O3 -Wall -Wextra -Werror
    -ffp-contract=off -Rpass-analysis=kernel-resource-usage ${HIP_ARCH_FLAGS})
target_link_libraries(uka-nano-bench PRIVATE amdhip64)
if("gfx1201" IN_LIST UKA_HIP_ARCHS)
    set_target_properties(uka-nano-bench PROPERTIES EXCLUDE_FROM_ALL FALSE)
    uka_add_test(uka-nano-dsa gpu-smoke uka-nano-bench --dsa)
    uka_add_test(uka-nano-dsa-mqa gpu-smoke uka-nano-bench --dsa-mqa)
    uka_add_test(uka-nano-exl3 gpu-smoke uka-nano-bench --exl3)
endif()

# Standalone Nano text inference. Keep model files optional in normal CI.
find_library(UKA_PCRE2_8 pcre2-8)
if(UKA_PCRE2_8)
    add_library(uka_nano_vision STATIC src/nano/vision.cpp)
    target_compile_options(uka_nano_vision PRIVATE -O3 -Wall -Wextra -Werror)
    target_link_libraries(uka_nano_vision PUBLIC uka_multimodal)
    add_executable(uka-nano-vision-test src/nano/vision_test.cpp)
    uka_add_test(uka-nano-vision cpu-fast uka-nano-vision-test)
    add_executable(uka-nano-tekken-test src/nano/tekken_test.cpp)
    add_executable(uka-nano-generate EXCLUDE_FROM_ALL src/nano/generate.cpp)
    foreach(target uka-nano-vision-test uka-nano-tekken-test uka-nano-generate)
        target_link_libraries(${target} PRIVATE uka_nano_vision)
        target_compile_features(${target} PRIVATE cxx_std_20)
        target_include_directories(${target} PRIVATE include)
        target_compile_options(${target} PRIVATE -O3 -Wall -Wextra -Werror -ffp-contract=off)
        target_link_libraries(${target} PRIVATE ${UKA_PCRE2_8})
    endforeach()
    target_compile_definitions(uka-nano-generate PRIVATE UKA_NANO_CHUNK=${UKA_NANO_CHUNK})
    target_compile_options(uka-nano-generate PRIVATE -Rpass-analysis=kernel-resource-usage ${HIP_ARCH_FLAGS})
    target_link_libraries(uka-nano-generate PRIVATE amdhip64)
    # Optional real-checkpoint cache parity test, outside the CPU/smoke lanes.
    add_executable(uka-nano-exl3-cache-test EXCLUDE_FROM_ALL src/nano/exl3_cache_test.cpp)
    target_compile_features(uka-nano-exl3-cache-test PRIVATE cxx_std_20)
    target_include_directories(uka-nano-exl3-cache-test PRIVATE include)
    target_compile_definitions(uka-nano-exl3-cache-test PRIVATE UKA_NANO_CHUNK=${UKA_NANO_CHUNK})
    target_compile_options(uka-nano-exl3-cache-test PRIVATE -O3 -Wall -Wextra -Werror
        -ffp-contract=off ${HIP_ARCH_FLAGS})
    target_link_libraries(uka-nano-exl3-cache-test PRIVATE amdhip64 ${UKA_PCRE2_8})
    add_custom_target(uka-nano
        COMMAND ${CMAKE_COMMAND} -E create_symlink $<TARGET_FILE_NAME:uka-nano-generate> $<TARGET_FILE_DIR:uka-nano-generate>/uka-nano
        DEPENDS uka-nano-generate)
    # Same Nano inference path with the HIP host API replaced by the native
    # KFD/PM4 shim, so the process owns its GPU VM, its queues and its
    # doorbells. The GPU-originated launch channel needs that ownership: KFD
    # binds a VM to the render node file that acquired it, so a second runtime
    # inside a libamdhip64 process cannot dispatch into the model's buffers.
    add_executable(uka-nano-generate-native EXCLUDE_FROM_ALL
        src/direct_reader.cpp
        src/nano/generate.cpp
        src/kernels/native_runtime_ops.hip
        src/runtime/amd/native.cpp
        src/runtime/amd/hsaco.cpp
        src/runtime/amd/hsaco_audit.cpp
        src/runtime/amd/hip_shim.cpp)
    target_compile_features(uka-nano-generate-native PRIVATE cxx_std_23)
    target_include_directories(uka-nano-generate-native PRIVATE include src/runtime/amd)
    target_compile_definitions(uka-nano-generate-native PRIVATE UKA_NATIVE_PROCESS=1 UKA_NANO_ACCESS=1)
    target_compile_definitions(uka-nano-generate-native PRIVATE UKA_NANO_CHUNK=${UKA_NANO_CHUNK})
    target_compile_options(uka-nano-generate-native PRIVATE -O3 -Wall -Wextra -Werror
        -Wno-unused-parameter -Wno-unused-result -Wno-unused-value
        -ffp-contract=off -Rpass-analysis=kernel-resource-usage ${HIP_ARCH_FLAGS})
    target_link_options(uka-nano-generate-native PRIVATE -no-hip-rt)
    target_link_libraries(uka-nano-generate-native PRIVATE uka_nano_vision ${UKA_PCRE2_8}
        OpenSSL::Crypto ${UKA_LLVM_LIBRARY})
    foreach(suffix "" "-native")
        set(generator uka-nano-generate${suffix})
        set(server uka-nano-serve${suffix})
        add_custom_target(${server}
            COMMAND ${CMAKE_COMMAND} -E create_symlink $<TARGET_FILE_NAME:${generator}> $<TARGET_FILE_DIR:${generator}>/${server}
            DEPENDS ${generator})
    endforeach()
    if(DEFINED ENV{UKA_NANO_MODEL_DIR})
        uka_add_test(uka-nano-tekken cpu-fast uka-nano-tekken-test "$ENV{UKA_NANO_MODEL_DIR}")
    endif()
endif()

add_executable(uka-nano-device-test EXCLUDE_FROM_ALL src/nano/device_test.cpp)
target_compile_features(uka-nano-device-test PRIVATE cxx_std_20)
target_include_directories(uka-nano-device-test PRIVATE include)
target_compile_options(uka-nano-device-test PRIVATE -O3 -Wall -Wextra -Werror
    -ffp-contract=off ${HIP_ARCH_FLAGS})
target_link_libraries(uka-nano-device-test PRIVATE amdhip64)

# ---------------------------------------------------------------------------
# Muse Glimmer 1.5 30B packed INT4 (P0): canonical SafeTensors header/index
# validator and the fractional_q4 (gs256 weights, gs32 global KV) / W4A8 CPU
# reference. Independent of the Qwen4/EXL3/Nano paths, CPU-only, and no model
# weights are read, downloaded or required.
# ---------------------------------------------------------------------------
add_library(uka_glimmer STATIC
    src/glimmer/glimmer_fractional_q4.cpp
    src/glimmer/glimmer_json.cpp
    src/glimmer/glimmer_safetensors.cpp)
target_include_directories(uka_glimmer PUBLIC include)
target_compile_features(uka_glimmer PUBLIC cxx_std_23)
target_compile_options(uka_glimmer PRIVATE -O3 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off)

add_executable(uka-glimmer-fractional-q4-test src/glimmer/glimmer_fractional_q4_test.cpp)
target_link_libraries(uka-glimmer-fractional-q4-test PRIVATE uka_glimmer)
target_compile_options(uka-glimmer-fractional-q4-test PRIVATE -O2 -Wall -Wextra -Werror -ffp-contract=off)
uka_add_test(uka-glimmer-fractional-q4 cpu-fast uka-glimmer-fractional-q4-test
             "${CMAKE_CURRENT_SOURCE_DIR}/src/glimmer/fixtures/synthetic_vectors.json")

add_executable(uka-glimmer-safetensors-test src/glimmer/glimmer_safetensors_test.cpp)
target_link_libraries(uka-glimmer-safetensors-test PRIVATE uka_glimmer)
target_compile_options(uka-glimmer-safetensors-test PRIVATE -O2 -Wall -Wextra -Werror -ffp-contract=off)
uka_add_test(uka-glimmer-safetensors cpu-fast uka-glimmer-safetensors-test)

# ---------------------------------------------------------------------------
# Muse Glimmer 1.5 30B text graph (P2): scalar CPU oracle (52 layers, centered
# RMSNorm, hybrid BF16-ring / gs32-INT4 KV) and the HIP executor that mirrors it.
# ---------------------------------------------------------------------------
add_library(uka_glimmer_graph STATIC
    src/glimmer/glimmer_graph.cpp
    src/glimmer/glimmer_loader.cpp
    src/glimmer/glimmer_drafter.cpp
    src/glimmer/glimmer_speculative.cpp
    src/glimmer/glimmer_tokenizer.cpp
    src/glimmer/glimmer_chat.cpp)
target_link_libraries(uka_glimmer_graph PUBLIC uka_glimmer)
target_include_directories(uka_glimmer_graph PUBLIC include
    ${CMAKE_CURRENT_SOURCE_DIR}/src/nano)
target_compile_features(uka_glimmer_graph PUBLIC cxx_std_23)
target_compile_options(uka_glimmer_graph PRIVATE -O3 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off)

add_executable(uka-glimmer-graph-test src/glimmer/glimmer_graph_test.cpp)
target_link_libraries(uka-glimmer-graph-test PRIVATE uka_glimmer_graph)
target_compile_options(uka-glimmer-graph-test PRIVATE -O2 -Wall -Wextra -Werror
    -fno-fast-math -ffp-contract=off)
uka_add_test(uka-glimmer-graph cpu-fast uka-glimmer-graph-test)

add_executable(uka-glimmer-drafter-test src/glimmer/glimmer_drafter_test.cpp)
target_link_libraries(uka-glimmer-drafter-test PRIVATE uka_glimmer_graph)
target_compile_options(uka-glimmer-drafter-test PRIVATE -O2 -Wall -Wextra -Werror
    -fno-fast-math -ffp-contract=off)
uka_add_test(uka-glimmer-drafter cpu-fast uka-glimmer-drafter-test)

add_executable(uka-glimmer-speculative-test src/glimmer/glimmer_speculative_test.cpp)
target_link_libraries(uka-glimmer-speculative-test PRIVATE uka_glimmer_graph)
target_compile_options(uka-glimmer-speculative-test PRIVATE -O2 -Wall -Wextra -Werror
    -fno-fast-math -ffp-contract=off)
uka_add_test(uka-glimmer-speculative cpu-fast uka-glimmer-speculative-test)

add_executable(uka-glimmer-hcp-test src/glimmer/glimmer_hcp_test.cpp)
target_link_libraries(uka-glimmer-hcp-test PRIVATE uka_glimmer_graph)
target_compile_options(uka-glimmer-hcp-test PRIVATE -O2 -Wall -Wextra -Werror
    -fno-fast-math -ffp-contract=off)
uka_add_test(uka-glimmer-hcp cpu-fast uka-glimmer-hcp-test)

# The engine-side contracts are header-only and host-only, so this lane needs
# no card: it pins S5/S7/S8/S10 for the EXL3 and MIX1 decode paths.
add_executable(uka-engine-hcp-test src/engine_hcp_test.cpp)
target_include_directories(uka-engine-hcp-test PRIVATE include)
target_compile_options(uka-engine-hcp-test PRIVATE -O2 -Wall -Wextra -Werror
    -fno-fast-math -ffp-contract=off)
uka_add_test(uka-engine-hcp cpu-fast uka-engine-hcp-test)

add_executable(uka-glimmer-loader-test src/glimmer/glimmer_loader_test.cpp)
target_link_libraries(uka-glimmer-loader-test PRIVATE uka_glimmer_graph)
target_compile_options(uka-glimmer-loader-test PRIVATE -O2 -Wall -Wextra -Werror
    -fno-fast-math -ffp-contract=off)
uka_add_test(uka-glimmer-loader cpu-integration uka-glimmer-loader-test)

set(UKA_GLIMMER_HIP_SOURCES
    src/glimmer/glimmer_w4a8_gpu.hip
    src/glimmer/glimmer_drafter_gpu.hip
    src/glimmer/glimmer_speculative_gpu.hip)
set_source_files_properties(${UKA_GLIMMER_HIP_SOURCES} PROPERTIES LANGUAGE CXX)
set_source_files_properties(${UKA_GLIMMER_HIP_SOURCES} PROPERTIES COMPILE_OPTIONS "-x;hip")
add_library(uka_glimmer_gpu STATIC ${UKA_GLIMMER_HIP_SOURCES})
target_link_libraries(uka_glimmer_gpu PUBLIC uka_glimmer_graph PRIVATE amdhip64)
target_include_directories(uka_glimmer_gpu PUBLIC include)
target_compile_features(uka_glimmer_gpu PUBLIC cxx_std_23)
target_compile_options(uka_glimmer_gpu PRIVATE -O3 -Wall -Wextra -Werror
    -fno-fast-math -ffp-contract=off ${HIP_ARCH_FLAGS})

set_source_files_properties(src/glimmer/glimmer_feedback_test.hip PROPERTIES
    LANGUAGE CXX COMPILE_OPTIONS "-x;hip")
add_library(uka_glimmer_feedback_test OBJECT src/glimmer/glimmer_feedback_test.hip)
target_link_libraries(uka_glimmer_feedback_test PRIVATE uka_glimmer_graph)
target_compile_options(uka_glimmer_feedback_test PRIVATE -O2 -Wall -Wextra -Werror
    -fno-fast-math -ffp-contract=off ${HIP_ARCH_FLAGS})
add_executable(uka-glimmer-gpu-test src/glimmer/glimmer_gpu_test.cpp
    $<TARGET_OBJECTS:uka_glimmer_feedback_test>)
target_link_libraries(uka-glimmer-gpu-test PRIVATE uka_glimmer_gpu)
target_compile_options(uka-glimmer-gpu-test PRIVATE -O2 -Wall -Wextra -Werror
    -fno-fast-math -ffp-contract=off)
uka_add_test(uka-glimmer-gpu gpu-smoke uka-glimmer-gpu-test)

add_executable(uka-glimmer-bench EXCLUDE_FROM_ALL src/glimmer/glimmer_bench.cpp)
target_link_libraries(uka-glimmer-bench PRIVATE uka_glimmer_gpu)
target_compile_options(uka-glimmer-bench PRIVATE -O3 -Wall -Wextra -Werror
    -fno-fast-math -ffp-contract=off ${HIP_ARCH_FLAGS})

add_executable(uka-glimmer-run EXCLUDE_FROM_ALL
    src/glimmer/glimmer_run.cpp
    src/glimmer/glimmer_server.cpp)
target_link_libraries(uka-glimmer-run PRIVATE uka_glimmer_gpu)
target_compile_options(uka-glimmer-run PRIVATE -O3 -Wall -Wextra -Werror
    -fno-fast-math -ffp-contract=off ${HIP_ARCH_FLAGS})

# Optional: validate the pinned official header snapshots when the (gitignored)
# implementation handoff directory is available.
set(UKA_GLIMMER_HANDOFF_DIR "" CACHE PATH "Muse Glimmer INT4 handoff root (metadata/ + upstream/)")
if(UKA_GLIMMER_HANDOFF_DIR)
    uka_add_test(uka-glimmer-handoff-headers cpu-integration uka-glimmer-safetensors-test
                 --handoff "${UKA_GLIMMER_HANDOFF_DIR}")
endif()

add_executable(uka-native-readback-test tools/native_readback_test.cpp)
target_include_directories(uka-native-readback-test PRIVATE src)
target_compile_options(uka-native-readback-test PRIVATE -Wall -Wextra -Werror)
uka_add_test(uka-native-readback cpu-fast uka-native-readback-test)

add_executable(uka-native-dependencies-test tools/native_dependencies_test.cpp)
target_include_directories(uka-native-dependencies-test PRIVATE src/runtime/amd)
target_compile_options(uka-native-dependencies-test PRIVATE -Wall -Wextra -Werror)
uka_add_test(uka-native-dependencies cpu-fast uka-native-dependencies-test)

add_executable(uka-reasoning-test src/reasoning_test.cpp src/tokenizer.cpp)
target_compile_options(uka-reasoning-test PRIVATE -O2 -Wall -Wextra -Werror)
target_link_libraries(uka-reasoning-test PRIVATE uka_glimmer_graph)
if(UKA_PCRE2_8)
    target_compile_definitions(uka-reasoning-test PRIVATE UKA_TEST_TEKKEN)
    target_link_libraries(uka-reasoning-test PRIVATE uka_nano_vision ${UKA_PCRE2_8})
endif()
uka_add_test(uka-reasoning cpu-fast uka-reasoning-test)
uka_add_test(uka-chat-tools cpu-fast uka-reasoning-test --tools)
if(Python3_Interpreter_FOUND)
    uka_add_test(uka-structured-output-http cpu-fast "${Python3_EXECUTABLE}"
                 "${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_structured_output_http_cpu.py"
                 $<TARGET_FILE:uka-reasoning-test> $<TARGET_FILE:uka-server-cpu-fixture>)
    uka_add_test(uka-reasoning-http cpu-fast "${Python3_EXECUTABLE}"
                 "${CMAKE_CURRENT_SOURCE_DIR}/scripts/test_reasoning_http_cpu.py"
                 $<TARGET_FILE:uka-reasoning-test> $<TARGET_FILE:uka-server-cpu-fixture>)
endif()

set(UKA_PCLQ_KIT "" CACHE PATH "Read-only KRT kit containing amd/real")
if(UKA_PCLQ_KIT)
    find_package(OpenSSL REQUIRED COMPONENTS Crypto)
    set(krt_real "${UKA_PCLQ_KIT}/amd/real")
    set(pclq_build "${CMAKE_CURRENT_BINARY_DIR}/pclq-krt")
    file(MAKE_DIRECTORY "${pclq_build}/amd/np4")
    # KRT normally constructs blobs from CPU test cases. Add a cache constructor
    # to a private copy, leaving all device functions unchanged.
    file(READ "${krt_real}/blob.hpp" blob_header)
    string(REPLACE "struct Blob{" "struct Blob{ explicit Blob(vector<U> words):v(std::move(words)){}"
           blob_header "${blob_header}")
    file(CONFIGURE OUTPUT "${pclq_build}/blob.hpp" CONTENT "${blob_header}" @ONLY)
    configure_file("${krt_real}/dispatch.hpp" "${pclq_build}/dispatch.hpp" COPYONLY)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${krt_real}/blob.hpp")
    set_source_files_properties(src/glimmer/pclq.hip src/glimmer/pclq_pack.hip
        PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-x;hip")
    add_dependencies(uka uka-glimmer-run)
    add_library(uka_pclq STATIC src/glimmer/pclq.hip)
    target_include_directories(uka_pclq PRIVATE "${pclq_build}")
    target_link_libraries(uka_pclq PRIVATE OpenSSL::Crypto amdhip64)
    target_link_libraries(uka_glimmer_gpu PRIVATE uka_pclq)
    target_compile_definitions(uka_glimmer_gpu PRIVATE UKA_PCLQ)
    add_executable(uka-pclq-audit EXCLUDE_FROM_ALL src/glimmer/pclq_audit.cpp)
    target_link_libraries(uka-pclq-audit PRIVATE uka_pclq)
    add_executable(uka-glimmer-history-check EXCLUDE_FROM_ALL tools/glimmer_history_check.cpp)
    target_link_libraries(uka-glimmer-history-check PRIVATE uka_glimmer_gpu)
    target_compile_options(uka-glimmer-history-check PRIVATE -O2 -Wall -Wextra -Werror
        -fno-fast-math -ffp-contract=off ${HIP_ARCH_FLAGS})

    # Direct runners own the selected GPU in separate processes. Share the
    # PCLQ object without inheriting the HIP runtime from the HIP library.
    add_library(uka_glimmer_direct OBJECT
        ${UKA_GLIMMER_HIP_SOURCES}
        src/runtime/amd/glimmer_ptds.cpp
        src/kernels/native_runtime_ops.hip
        src/runtime/amd/hsaco.cpp
        src/runtime/amd/hsaco_audit.cpp)
    target_link_libraries(uka_glimmer_direct PRIVATE uka_glimmer_graph)
    target_include_directories(uka_glimmer_direct PRIVATE src/runtime/amd)
    target_compile_definitions(uka_glimmer_direct PRIVATE UKA_PCLQ UKA_GLIMMER_NATIVE)
    target_compile_options(uka_glimmer_direct PRIVATE -O3 -Wall -Wextra -Werror
        -fno-fast-math -ffp-contract=off ${HIP_ARCH_FLAGS})

    function(uka_glimmer_worker backend)
        set(lib "uka_glimmer_${backend}")
        add_library(${lib} STATIC ${ARGN} $<TARGET_OBJECTS:uka_glimmer_direct>
            $<TARGET_OBJECTS:uka_pclq>)
        target_include_directories(${lib} PRIVATE src/runtime/amd)
        target_compile_definitions(${lib} PRIVATE UKA_GLIMMER_NATIVE)
        target_compile_options(${lib} PRIVATE -O3 -Wall -Wextra -Werror
            -Wno-unused-parameter -Wno-unused-result -Wno-unused-value)
        target_link_options(${lib} INTERFACE -no-hip-rt)
        target_link_libraries(${lib} PUBLIC uka_glimmer_graph PRIVATE
            OpenSSL::Crypto ${UKA_LLVM_LIBRARY})
        add_executable(uka-glimmer-run-${backend} EXCLUDE_FROM_ALL
            src/glimmer/glimmer_run.cpp src/glimmer/glimmer_server.cpp)
        target_compile_definitions(uka-glimmer-run-${backend} PRIVATE
            UKA_GLIMMER_BACKEND="${backend}")
        add_executable(uka-glimmer-gpu-test-${backend} EXCLUDE_FROM_ALL
            src/glimmer/glimmer_gpu_test.cpp $<TARGET_OBJECTS:uka_glimmer_feedback_test>)
        add_executable(uka-pclq-audit-${backend} EXCLUDE_FROM_ALL src/glimmer/pclq_audit.cpp)
        foreach(tool uka-glimmer-run uka-glimmer-gpu-test uka-pclq-audit)
            target_link_libraries(${tool}-${backend} PRIVATE ${lib})
            target_compile_options(${tool}-${backend} PRIVATE -O3 -Wall -Wextra -Werror
                -fno-fast-math -ffp-contract=off ${HIP_ARCH_FLAGS})
        endforeach()
        add_dependencies(uka uka-glimmer-run-${backend})
    endfunction()

    uka_glimmer_worker(native src/runtime/amd/native.cpp src/runtime/amd/hip_shim.cpp)
    add_dependencies(uka-native uka-glimmer-run-native)

    # Optional ROCr comparison worker. It shares only kernels and the
    # Clang ABI helpers with the KFD worker. Each worker owns its own VM.
    option(UKA_GLIMMER_AQL "Build the experimental Glimmer HSA queue runner" OFF)
    if(UKA_GLIMMER_AQL)
        get_filename_component(hip_bin "${CMAKE_CXX_COMPILER}" DIRECTORY)
        find_library(UKA_GLIMMER_HSA_LIBRARY hsa-runtime64 HINTS "${hip_bin}/../lib" REQUIRED)
        find_path(UKA_GLIMMER_HSA_INCLUDE hsa/hsa.h HINTS "${hip_bin}/../include" REQUIRED)
        set_source_files_properties(src/runtime/amd/glimmer_aql_steps.hip PROPERTIES
            LANGUAGE CXX COMPILE_OPTIONS "-x;hip;-fno-fast-math;-ffp-contract=off;${HIP_ARCH_FLAGS}")
        uka_glimmer_worker(aql src/runtime/amd/glimmer_aql.cpp src/runtime/amd/glimmer_aql_steps.hip)
        target_compile_definitions(uka-glimmer-run-aql PRIVATE UKA_GLIMMER_AQL)
        target_include_directories(uka_glimmer_aql PRIVATE "${UKA_GLIMMER_HSA_INCLUDE}")
        target_link_libraries(uka_glimmer_aql PRIVATE ${UKA_GLIMMER_HSA_LIBRARY})
    endif()

    add_executable(uka-pclq-pack EXCLUDE_FROM_ALL src/glimmer/pclq_pack.hip)
    set_target_properties(uka-pclq-pack PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${pclq_build}")
    target_link_libraries(uka-pclq-pack PRIVATE amdhip64)
    foreach(target uka_pclq uka-pclq-pack)
        target_include_directories(${target} PRIVATE "${krt_real}")
        target_compile_features(${target} PRIVATE cxx_std_20)
        target_compile_options(${target} PRIVATE -O3 -ffp-contract=off -DDIRECT_RT
            -fgpu-default-stream=per-thread ${HIP_ARCH_FLAGS})
    endforeach()
    find_program(PCLQ_GXX g++ REQUIRED)
    add_custom_command(OUTPUT "${pclq_build}/amd/np4/libnp4.so"
        COMMAND "${PCLQ_GXX}" -shared -O3 -fopenmp -fPIC -std=c++17 -ffp-contract=off
            "${UKA_PCLQ_KIT}/amd/model/code/pclq_rt_transcode_cpu.cpp"
            -o "${pclq_build}/amd/np4/libnp4.so"
        DEPENDS "${UKA_PCLQ_KIT}/amd/model/code/pclq_rt_transcode_cpu.cpp" VERBATIM)
    add_custom_target(uka-pclq-np4 DEPENDS "${pclq_build}/amd/np4/libnp4.so")
    add_dependencies(uka-pclq-pack uka-pclq-np4)
endif()
