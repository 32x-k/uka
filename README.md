# uka（宇迦）

Zero-dependency C++23 + Native HIP LLM / VLM inference engine tailored for dual-GPU AMD workstations:
- **Primary GPU**: AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB GDDR6, OCuLink ~7.2 GB/s)
- **Helper GPU**: AMD Radeon 8060S (`gfx1151`, 96 GiB UMA zero-copy Cold Expert execution)
- **Target Model**: `Qwen3.8-Flash-Next` (125B MoE, 48 layers: 36 GDN + 12 QSA, 512 experts top-10, Hyper-Connections, PLE)

No external inference, BLAS, HTTP, JSON, or SYCL libraries required.

---

## Key Features
- **Dual-GPU Heterogeneous MoE Execution**: Hot experts resident in R9700 VRAM (non-uniform latency-aware per-layer allocation) + Cold experts executed directly on 8060S UMA in parallel (0 OCuLink weight transfers at runtime).
- **Parallel Model Loading**: Double-buffered pinned hot-expert DMA + concurrent 8060S UMA shard pinning (**~11.9 s** full load).
- **2-Stage WMMA Chunkwise WY GDN + `64×64` Grouped MoE WMMA + Vectorized FlashAttention-2** on RDNA 4 (`gfx1201`) & RDNA 3.5 (`gfx1151`).
- **INT8 KV Cache (`--kv-int8`)**: Per-32-block symmetric INT8 KV with raw INT8 LDS + hardware `__builtin_amdgcn_sudot4` FlashDecoding (halves 128K KV VRAM `3.00 -> 1.59 GiB`).
- **Lossless Speculative Decoding**:
  - **MTP** (`--mtp`): 100% R9700-resident, HIP-graphed, lossless greedy & rejection sampling.
  - **Japanese/CJK DFlash2** (`--dflash2`): Parallel block-diffusion drafter with `cjk64k` gathered vocab (170 MiB), 75-kernel HIP Graph, and adaptive Burst-15 verify (`T ∈ {2,3,4,6,8,12,16}`).
- **Native HIP Vision Encoder (`--mmproj` / `--image`)**: 27-layer Qwen3-VL ViT + 2D Vision RoPE + 2×2 Spatial Patch Merger (`450.5 MiB UKA_Q8`), supporting PPM natively and PNG/JPEG/WebP via `ffmpeg`, plus OpenAI `image_url` (base64).
- **Chinese Token Filter**: `--ban-zh` (soft `-8.0`), `--ban-zh-hard` (`-inf`), `--ban-zh-jis2013` (JIS X 0213:2004).
- **Sampling & Multi-turn Prefix Cache**: `--temp`, `--top-p`, `--top-k`, `--repeat-penalty`, `--seed`, automatic KV+GDN+PLE prefix reuse.
- **OpenAI-Compatible HTTP/SSE Server (`--serve`)**: Raw POSIX sockets (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, SSE streaming, CORS, graceful `SIGINT`/`SIGTERM` shutdown).
- **Offline Expert Placement Evaluator**: `--expert-trace <csv>` (zero overhead when disabled) + `tools/expert_oracle.py`.

---

## Verified Benchmarks (`Qwen3.8-Flash-Next-UD-Q4_K_XL`, `--kv-int8`)

| Benchmark | Speed / Latency |
| :--- | :--- |
| **Model Load** (125B, warm cache) | **11.9〜12.3 s** |
| **2K Prefill** (Unseen text) | **1,584.5 tok/s** (1.29 s) |
| **8K Prefill** (Unseen text) | **1,698.4 tok/s** (4.82 s) |
| **16K Prefill** (Unseen text, INT8 / FP16 KV) | **1,649.9 / 1,621.9 tok/s** (9.93 / 10.10 s) |
| **36K Prefill** (Unseen text, `--hot-experts 155`) | **1,405.0 tok/s** (26.24 s) |
| **128K Prefill** (Unseen text, `--hot-experts 150`) | **655.8 tok/s** (199.9 s) |
| **128K Base Decode** (`--hot-experts 150`) | **31.79 tok/s** |
| **Short Base Decode** (Unseen Rust / JA) | **49.74 / 47.90 tok/s** |
| **Short MTP Decode** (Unseen Rust) | **69.42 tok/s** |
| **Short DFlash2 Decode** (Rust Burst-15 / JA `--ban-zh`) | **61.71 / 58.98 tok/s** |
| **Vision Encode** (`1414×2000 → 640×896`, 560 tokens) | **621.6 ms** |

---

## Build
```bash
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=/opt/rocm/bin/hipcc
cmake --build build -j16
```

---

## Usage Examples

### 1. OpenAI-Compatible Chat + Vision Server (DFlash2 + Japanese Filter + 128K INT8 KV)
```bash
./build/uka \
  --model /path/to/docs/Strata-data/models/UD-Q4_K_XL \
  --mmproj /path/to/docs/Strata-data/models/mmproj-Qwen3.8-Flash-Next-BF16.gguf \
  --dflash2 /path/to/projects/uka/models/dflash2 --dflash2-drafts 15 \
  --ban-zh --kv-int8 --hot-experts 150 --max-seq 131072 \
  --serve 0.0.0.0:8080
```

### 2. CLI Vision Inference
```bash
./build/uka \
  --model /path/to/docs/Strata-data/models/UD-Q4_K_XL \
  --mmproj /path/to/docs/Strata-data/models/mmproj-Qwen3.8-Flash-Next-BF16.gguf \
  --image /path/to/image.jpg \
  --dflash2 /path/to/projects/uka/models/dflash2 --ban-zh --kv-int8 --hot-experts 150 \
  --prompt "この画像の内容を日本語で説明してください。" --max-tokens 256
```

### 3. Expert Routing Profiler & Offline Evaluator
```bash
./build/uka --no-save-profile --kv-int8 --hot-experts 155 --max-tokens 256 \
  --expert-trace trace.csv --prompt "日本の四季について教えてください。"
python3 tools/expert_oracle.py --trace trace.csv --overlap 0.0
```
