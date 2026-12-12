# uka（宇迦）

> For Japanese documentation, see [README.ja.md](README.ja.md).

Minimal-dependency C++23 + Native HIP LLM / VLM inference engine built for AMD GPUs, specifically targeting **AMD Strix Halo (`gfx1151` UMA)** and **RDNA 4 (`gfx1201`)** single/dual-GPU workstations. The build uses ROCm, OpenSSL Crypto, json-c, and libLLVM. No external inference, BLAS, HTTP, or SYCL libraries are required.

## Supported Models
- **125B MoE (`Vemloir-125B-EXL3-4.05bpw-H8` / `Qwen3.8-Flash-Next-EXL3-2.18bpw` / `Qwen3.8-Flash-Next-UD-Q4_K_XL`)**: 48 layers (36 GDN + 12 QSA), 512 experts top-10, Hyper-Connections, PLE (GGUF / EXL3 + Native `NG8` PLE)
- **35B MoE (`Qwen4-35B-A3B-UD-Q4_K_M`)**: GGUF (single R9700 all-expert resident)

## Development & Benchmark Environment
- **Primary GPU**: AMD Radeon AI PRO R9700 (`gfx1201` / RDNA 4, 32 GiB GDDR6, OCuLink ~7.2 GB/s)
- **Helper / UMA GPU**: AMD Radeon 8060S (Strix Halo / `gfx1151` / RDNA 3.5, 96 GiB UMA zero-copy Cold Expert execution)

---

## Verified Benchmarks

Average throughput with strict lossless speculative decoding (256/256 generated tokens matched). See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for long-context (32K–256K), per-prompt, multi-session batching, tokenizer/loader, and Native AMD Runtime microbenchmarks.

| Model (Quantization) | Setup | Prefill 16K (tok/s) | Decode avg (tok/s) |
| :--- | :--- | ---: | ---: |
| **`Vemloir-125B-EXL3-4.05bpw-H8`** + Native `NG8` PLE | R9700 + 8060S | **761.4** | **59.1** |
| **`Qwen3.8-Flash-Next-EXL3-2.18bpw`** | R9700 + 8060S | **1,094.8** | **71.5** |
| **`Qwen3.8-Flash-Next-UD-Q4_K_XL`** (GGUF) | R9700 + 8060S | **1,649.9** | **60.3** |
| **`Qwen4-35B-A3B-UD-Q4_K_M`** (GGUF) | Single R9700 | **971.1** | **122.9** |

---

## Technical Overview
- **Dual-GPU Heterogeneous MoE Execution**: Hot experts resident in R9700 VRAM (per-layer allocation) + Cold experts executed directly on Strix Halo (8060S) UMA in parallel (0 OCuLink weight transfers at runtime).
- **EXL3 (`--exl3`) & Fast Model Loading**: Supports `2..8 bpw` mixed-bitrate EXL3 (`Vemloir-125B-EXL3-4.05bpw-H8`, `Qwen3.8-Flash-Next-EXL3-2.18bpw`). Double-buffered pinned hot-expert DMA + concurrent 8060S UMA shard pinning (**~11.9 s** warm GGUF load), plus `O_DIRECT` model loader (`UKA_DIRECT_LOAD=1`) delivering **3.17×** faster cold load (**93.2 s → 29.4 s**).
- **Native EXL3 `NG8` PLE**: Automatically uses `ngram_embedding-*.safetensors` when present (`UKA_PLE_SOURCE=gguf` overrides to GGUF). `UKA_PLE_BACKEND` accepts `async_io_uring` (default, falls back to `buffered_pread`), `buffered_pread`, `mmap`, or `resident_RAM` (~48.3 GiB for Vemloir NG8); `UKA_PLE_CACHE_GIB` sets the packed-row LRU budget (default 64 MiB, `0` disables LRU while keeping within-batch deduplication).
- **Dual-GPU Full-Layer HIP Graph (Plain M=1)**: Reduces host synchronization from **49 → 1/tok** and GraphLaunch from **193 → 2/tok**, achieving **45+ tok/s** Plain Decode.
- **DForkTree + EVICT Adaptive Tree (`UKA_TREE_SPEC=1 UKA_TREE_NODES=8 UKA_TREE_EVICT=1 UKA_TREE_EVICT_COMPACT=1`)**: Strictly lossless speculative decoding dynamically selecting `N ∈ {2,4,6,8}` from an EMA-free 0–128K static LUT + current confidence, with opt-in `UKA_TREE_SEQUOIA=1` and register-resident GDN Commit (`accepted_nodes >= 3`).
- **16K Prefill Acceleration & RDNA 4 / RDNA 3.5 Kernels**: 2-Stage WMMA Chunkwise WY GDN + `64×64` Grouped MoE WMMA + Vectorized FlashAttention-2 on RDNA 4 (`gfx1201`) & RDNA 3.5 (`gfx1151`), plus `gfx1151` 8060S cold MoE optimization (**+28.1%**), single UMA transfer (**+4.35%**), R9700 FP8 Dense 64-row weight reuse (**+13.9%**), and R9700 MoE weight reuse (**+0.9%**).
- **QSA Indexer Wave32 Shuffle & GDN Decode Fuse**: Wave32 Shuffle cuts Decode Top-K by **-40.8%** and boosts 32K Plain Decode by **+3.6%**; supports fused GDN decode via `UKA_GDN_DECODE_FUSE=1 UKA_GDN_DECODE_FUSE_IO=1`.
- **Default Optimizations**: `UKA_PF_GEMM_V5`, `UKA_GDN_DECODE_FUSE_IO`, `UKA_TREE_EVICT`, `UKA_TREE_EVICT_COMPACT`, `UKA_TREE_EVICT_ALLOW_N1`, `UKA_TREE_SELECTOR`, `UKA_RDNA4_NT_WEIGHTS`, `UKA_RDNA4_NT_QSA_KV`, and `UKA_PF_CASCADE_CHUNKS=2` (set `UKA_PF_CASCADE_CHUNKS=0|1|off|false` to restore legacy prefill).
- **O(N log N) Fast BPE Tokenizer**: Tokenizes 16K in **12.7 ms** (**2,680×**), 32K in **38.9 ms** (**4,793×**), and 128K in **218.7 ms** (**~14,000×**).
- **INT8 KV Cache (`--kv-int8`)**: Per-32-block symmetric INT8 KV with raw INT8 LDS + hardware `__builtin_amdgcn_sudot4` FlashDecoding (halves 128K KV VRAM `3.00 -> 1.59 GiB`).
- **Lossless Speculative Decoding (GGUF / General)**:
  - **MTP** (`--mtp`): 100% R9700-resident, HIP-graphed, lossless greedy & rejection sampling.
  - **DFlash2** (`--dflash2`): Supports external parallel block-diffusion drafter checkpoints (weights not bundled), with 75-kernel HIP Graph, optional subset-vocab gathering, and adaptive Burst-15 verify (`T ∈ {2,3,4,6,8,12,16}`).
- **Native HIP Vision Encoder (`--mmproj` / `--image`)**: 27-layer Qwen3-VL ViT + 2D Vision RoPE + 2×2 Spatial Patch Merger (`450.5 MiB UKA_Q8`), supporting PPM natively, PNG/JPEG/WebP via `ffmpeg`, and OpenAI `image_url` (inline base64 data URIs only).
- **Chinese Token Filter**: `--ban-zh` (soft `-8.0`), `--ban-zh-hard` (`-inf`), `--ban-zh-jis2013` (JIS X 0213:2004).
- **Sampling & Multi-turn Prefix Cache**: `--temp`, `--top-p`, `--top-k`, `--repeat-penalty`, `--seed`, automatic KV+GDN+PLE exact-prefix Radix Cache (`UKA_PREFIX_CHECKPOINT=1`).
- **OpenAI-Compatible HTTP/SSE Server (`--serve`)**: Raw POSIX sockets (`127.0.0.1` default, `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`, SSE streaming, graceful `SIGINT`/`SIGTERM` shutdown), Tool Calling (`tools` / `tool_calls`), `reasoning_content` split, optional `B=1..4` continuous batching, thinking-off (`chat_template_kwargs.enable_thinking=false` / `reasoning_effort="none"`), and final SSE chunk `timings` + `usage` (`stream_options.include_usage=true`).
- **Offline Expert Placement Evaluator**: `--expert-trace <csv>` (zero overhead when disabled) + `tools/expert_oracle.py`.

---

## Build

Install ROCm, CMake, Ninja, and the development packages for OpenSSL Crypto, json-c, and LLVM (including the shared libLLVM library).

```bash
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=/opt/rocm/bin/hipcc
cmake --build build -j16
```

---

## Usage Examples

### 1. OpenAI-Compatible Chat + Vision Server (DFlash2 + Chinese Token Suppression + 128K INT8 KV)
```bash
./build/uka \
  --model /path/to/models/UD-Q4_K_XL \
  --mmproj /path/to/models/mmproj-Qwen3.8-Flash-Next-BF16.gguf \
  --dflash2 /path/to/models/dflash2 --dflash2-drafts 15 \
  --ban-zh --kv-int8 --hot-experts 150 --max-seq 131072 \
  --serve 127.0.0.1:8080
```

HTTP batching is opt-in with `--max-batch-size 4` (or `UKA_HTTP_MAX_BATCH=4`; valid range 1–4, default 1). A value of 1 preserves the serialized single-request server. With batching enabled, an isolated request still uses the normal single-request decode path (including speculative decoding when configured). Concurrent greedy EXL3/INT8-KV requests are prefilled into independent slots and decoded together with `forward_batch_plain`; sampling requests that need host sampling are serialized rather than batched, so their parameters remain independent and exact.

### 2. EXL3 + DForkTree + EVICT Adaptive Tree Inference

Use a GGUF checkpoint matching the EXL3 model for the tokenizer and model configuration.

```bash
UKA_DIRECT_LOAD=1 UKA_GDN_DECODE_FUSE=1 UKA_GDN_DECODE_FUSE_IO=1 \
UKA_TREE_SPEC=1 UKA_TREE_NODES=8 UKA_TREE_EVICT=1 UKA_TREE_EVICT_COMPACT=1 \
./build/uka \
  --model /path/to/models/UD-Q4_K_XL \
  --exl3 /path/to/Qwen3.8-Flash-Next-exl3 \
  --kv-int8 --max-seq 131072 \
  --prompt "日本の四季について教えてください。" --max-tokens 256
```

### 3. CLI Vision Inference
```bash
./build/uka \
  --model /path/to/models/UD-Q4_K_XL \
  --mmproj /path/to/models/mmproj-Qwen3.8-Flash-Next-BF16.gguf \
  --image /path/to/image.jpg \
  --dflash2 /path/to/models/dflash2 --ban-zh --kv-int8 --hot-experts 150 \
  --prompt "この画像の内容を日本語で説明してください。" --max-tokens 256
```

### 4. Expert Routing Profiler & Offline Evaluator
```bash
./build/uka --no-save-profile --kv-int8 --hot-experts 155 --max-tokens 256 \
  --expert-trace trace.csv --prompt "日本の四季について教えてください。"
python3 tools/expert_oracle.py --trace trace.csv --overlap 0.0
```

### 5. Persistent Prefix Checkpoints

Set `UKA_PREFIX_DISK_DIR` when starting the HTTP server to enable the disk tier.
Use a dedicated directory per running server. `UKA_PREFIX_DISK_MAX_GB` sets the
capacity in GiB (default 32, zero disables the disk tier). Aligned RAM
checkpoints spill on eviction. A request with a nonempty `checkpoint_key`
persists its post-prefill snapshot immediately. Disk reuse is available for
greedy text requests with the default repeat penalty.

At startup the server fingerprints the model files, including the tokenizer,
and indexes the directory. It verifies the full file with SHA-256 before
restoring a match. A rejected file falls back to the remaining cache tiers or
cold prefill. The GPU verifier checks target token IDs after a restart and
reports warm streaming TTFT for 16K and 64K contexts.

```bash
DRY_RUN=1 scripts/prefix_hierarchy_gpu_verify.sh \
  --bin /path/to/uka --model /path/to/model --out /path/to/new-output-directory
```


## Notes & Disclaimers

### Drafter Weights Used in Benchmarks
- Model and drafter weights are not bundled in this repository, and each external model remains subject to its own license.
- Some 125B speculative decoding benchmarks use an **unpublished custom DFlash2 drafter** based on [`san-digital/Qwen3.8-Flash-Next-DFlash2`](https://huggingface.co/san-digital/Qwen3.8-Flash-Next-DFlash2), further distilled on Japanese, coding, and general distributions to improve alignment and acceptance rate with EXL3-quantized target models.
- In internal benchmarks, this custom drafter achieved roughly **+5–6% average** throughput over the public drafter, though the gain varies with prompt content and context length.
- Under all tested conditions, greedy output matches the same quantized target model without speculative decoding bit-for-bit. When using public drafter weights, acceptance length and `tok/s` may differ from the published numbers.

### Definition of "Strict Lossless"
- In this repository, **strict lossless** means that speculative decoding, prefix cache reuse, and kernel/runtime optimizations produce **100% bit-exact identical greedy (`temp=0`) token ID sequences** compared to running the **same quantized target model** without those optimizations. It does not mean lossless relative to the unquantized FP16/BF16 base weights.

### About This Project
- This is a personal hobby and research/development project exploring fast LLM inference on AMD GPUs. Published numbers are measurements from a specific test setup and do not guarantee performance, behavior, or compatibility on other environments.

### HTTP Server Security Notice
- The built-in HTTP server (`--serve`) is intended for **local development and trusted LAN use only** (default bind `127.0.0.1`, no authentication). Do **not** expose it directly to the public internet.

### Benchmark Scripts (`gpu-run` Wrapper)
- Some helper scripts under `scripts/` and `tools/` invoke `gpu-run`, a GPU lease wrapper used in the development environment. On standard environments, run the underlying `./build/uka ...` or `ctest` commands directly without `gpu-run`.

## License, Attributions & References
- **License**: [Apache License 2.0](LICENSE)
- **Third-Party Attributions**: [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)
- **Papers & Technical References**: [REFERENCES.md](REFERENCES.md)
