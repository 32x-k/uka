# uka（宇迦）

> For Japanese documentation, see [README.ja.md](README.ja.md).

Zero-dependency C++23 + Native HIP LLM / VLM inference engine tailored for dual-GPU AMD workstations:
- **Primary GPU**: AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB GDDR6, OCuLink ~7.2 GB/s)
- **Helper GPU**: AMD Radeon 8060S (`gfx1151`, 96 GiB UMA zero-copy Cold Expert execution)
- **Target Model**: `Qwen3.8-Flash-Next` (125B MoE, 48 layers: 36 GDN + 12 QSA, 512 experts top-10, Hyper-Connections, PLE, GGUF / EXL3)

No external inference, BLAS, HTTP, JSON, or SYCL libraries required.

---

## Key Features
- **Dual-GPU Heterogeneous MoE Execution**: Hot experts resident in R9700 VRAM (non-uniform latency-aware per-layer allocation) + Cold experts executed directly on 8060S UMA in parallel (0 OCuLink weight transfers at runtime).
- **EXL3 (`--exl3`) & Fast Model Loading**: Supports `Qwen3.8-Flash-Next-exl3` on R9700 + 8060S. Double-buffered pinned hot-expert DMA + concurrent 8060S UMA shard pinning (**~11.9 s** warm GGUF load), plus `O_DIRECT` model loader (`UKA_DIRECT_LOAD=1`) delivering **3.17×** faster cold load (**93.2 s → 29.4 s**).
- **Dual-GPU Full-Layer HIP Graph (Plain M=1)**: Reduces host synchronization from **49 → 1/tok** and GraphLaunch from **193 → 2/tok**, achieving **45+ tok/s** Plain Decode.
- **DForkTree + EVICT Adaptive Tree (`UKA_TREE_SPEC=1 UKA_TREE_NODES=8 UKA_TREE_EVICT=1 UKA_TREE_EVICT_COMPACT=1`)**: Strictly lossless speculative decoding dynamically selecting `N ∈ {2,4,6,8}` from an EMA-free 0–128K static LUT + current confidence (**70.6–72.5 tok/s** 8-prompt average, **93 tok/s** code refactoring, **+3.73%** 64K Decode), with opt-in `UKA_TREE_SEQUOIA=1`.
- **16K Prefill Acceleration & RDNA 4 / RDNA 3.5 Kernels**: 2-Stage WMMA Chunkwise WY GDN + `64×64` Grouped MoE WMMA + Vectorized FlashAttention-2 on RDNA 4 (`gfx1201`) & RDNA 3.5 (`gfx1151`), plus `gfx1151` 8060S cold MoE optimization (**+28.1%**), single UMA transfer (**+4.35%**), R9700 FP8 Dense 64-row weight reuse (**+13.9%**), and R9700 MoE weight reuse (**+0.9%**), reaching **1,130.1 tok/s** on EXL3 16K Plain Prefill with two CASCADE_EP chunks.
- **QSA Indexer Wave32 Shuffle & GDN Decode Fuse**: Wave32 Shuffle cuts Decode Top-K by **-40.8%** and boosts 32K Plain Decode by **+3.6%**; supports fused GDN decode via `UKA_GDN_DECODE_FUSE=1 UKA_GDN_DECODE_FUSE_IO=1`.
- **Default optimizations** include `UKA_PF_GEMM_V5`, `UKA_GDN_DECODE_FUSE_IO`, `UKA_TREE_EVICT`, `UKA_TREE_EVICT_COMPACT`, `UKA_TREE_EVICT_ALLOW_N1`, `UKA_TREE_SELECTOR`, `UKA_RDNA4_NT_WEIGHTS`, `UKA_RDNA4_NT_QSA_KV`, and `UKA_PF_CASCADE_CHUNKS=2`. Set `UKA_PF_CASCADE_CHUNKS` to `0`, `1`, `off`, or `false` to restore legacy prefill.
- **16K Tree Mode parity** was restored by selecting QSA sparse indexer tiles per node and updating pooled indexer keys when committing tree tokens.
- **O(N log N) Fast BPE Tokenizer**: Tokenizes 16K in **12.7 ms** (**2,680×**), 32K in **38.9 ms** (**4,793×**), and 128K in **218.7 ms** (0.22 s, **~14,000×**).
- **INT8 KV Cache (`--kv-int8`)**: Per-32-block symmetric INT8 KV with raw INT8 LDS + hardware `__builtin_amdgcn_sudot4` FlashDecoding (halves 128K KV VRAM `3.00 -> 1.59 GiB`).
- **Lossless Speculative Decoding (GGUF / General)**:
  - **MTP** (`--mtp`): 100% R9700-resident, HIP-graphed, lossless greedy & rejection sampling.
  - **Japanese/CJK DFlash2** (`--dflash2`): Parallel block-diffusion drafter with `cjk64k` gathered vocab (170 MiB), 75-kernel HIP Graph, and adaptive Burst-15 verify (`T ∈ {2,3,4,6,8,12,16}`).
- **Native HIP Vision Encoder (`--mmproj` / `--image`)**: 27-layer Qwen3-VL ViT + 2D Vision RoPE + 2×2 Spatial Patch Merger (`450.5 MiB UKA_Q8`), supporting PPM natively and PNG/JPEG/WebP via `ffmpeg`, plus OpenAI `image_url` (base64).
- **Chinese Token Filter**: `--ban-zh` (soft `-8.0`), `--ban-zh-hard` (`-inf`), `--ban-zh-jis2013` (JIS X 0213:2004).
- **Sampling & Multi-turn Prefix Cache**: `--temp`, `--top-p`, `--top-k`, `--repeat-penalty`, `--seed`, automatic KV+GDN+PLE prefix reuse.
- **OpenAI-Compatible HTTP/SSE Server (`--serve`)**: Raw POSIX sockets (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`, SSE streaming, CORS, graceful `SIGINT`/`SIGTERM` shutdown), optional 2–4 way continuous batching, thinking-off via `chat_template_kwargs.enable_thinking=false` or `reasoning_effort="none"`, and final `stream=true` SSE chunk output with `timings` (always) + `usage` (when `stream_options.include_usage=true`).
- **Offline Expert Placement Evaluator**: `--expert-trace <csv>` (zero overhead when disabled) + `tools/expert_oracle.py`.

---

## Native EXL3 NG8 PLE

When the `--exl3` directory contains NG8 `ngram_embedding-*.safetensors` shards,
UKA automatically uses those rows for PLE. Set `UKA_PLE_SOURCE=gguf` to use the
GGUF table with the same EXL3 checkpoint.

- `UKA_PLE_BACKEND` accepts `async_io_uring` (default), `buffered_pread`, `mmap`
  or `resident_RAM`. The default falls back to buffered reads when the ring
  is unavailable. The startup log reports the active backend.
- `UKA_PLE_CACHE_GIB` sets the packed-row cache budget. It defaults to 64 MiB and
  accepts fractional GiB. A value of zero disables the LRU while keeping
  within-batch row deduplication.
- `resident_RAM` copies the table into host memory (about 48.3 GiB for Vemloir
  NG8). The cache budget covers the row cache. The operating system manages
  the file page cache used by the streaming backends.

## Verified Benchmarks

### EXL3 (`Qwen3.8-Flash-Next-exl3`, R9700 + 8060S) & Shared Optimizations

| Benchmark | Speed / Latency |
| :--- | :--- |
| **Dual-GPU Full-Layer HIP Graph** (Plain M=1) | Plain Decode **45+ tok/s** (host sync 49 → 1/tok, GraphLaunch 193 → 2/tok) |
| **DForkTree + EVICT Adaptive Tree** (Lossless) | 8-prompt avg **70.6–72.5 tok/s**, code refactor **93 tok/s**, 64K Decode **+3.73%** |
| **16K Plain Prefill** (`UKA_PF_CASCADE_CHUNKS=2`, median of 3 runs) | **1,130.1 tok/s** |
| **O(N log N) BPE Tokenizer** (16K / 32K / 128K) | **12.7 ms** (2,680×) / **38.9 ms** (4,793×) / **218.7 ms** (0.22 s, ~14,000×) |
| **O_DIRECT Model Loader** (`UKA_DIRECT_LOAD=1`, cold) | **29.4 s** (**3.17×** faster vs 93.2 s) |
| **QSA Indexer Wave32 Shuffle** | Decode Top-K **-40.8%**, 32K Plain Decode **+3.6%** |

The `strata-bench` generation suite on `main@35da359` ran with `--tree-spec 8`, `UKA_PF_CASCADE_CHUNKS=2`, and `--hot-experts 320`.

| Context | TTFT | Prefill (engine) | Decode (client) |
| :--- | ---: | ---: | ---: |
| 32K | 37.00 s | 853.2 tok/s | 80.64 tok/s |
| 64K | 74.45 s | 861.1 tok/s | 75.70 tok/s |
| 128K | 148.70 s | 864.2 tok/s | 66.14 tok/s |

With `UKA_PREFIX_CHECKPOINT=1`, exact-prefix recurrent checkpoint reuse was strictly lossless. Second-turn warm TTFT was **601.9 ms** at 16K (**33.01×** faster than cold) and **1,276.8 ms** at 64K (**63.22×**).

#### Vemloir 125B EXL3 4.05bpw H8 + Native `NG8` PLE (R9700 + 8060S)

| Benchmark | Speed / Latency |
| :--- | :--- |
| **Short/Mid Speculative Decode** (Calibrated 4bpw EVICT LUT, 256/256 exact) | EN **58.49** / JP **50.14** / CODE **68.65** / Mean **59.09 tok/s** |
| **4K / 16K Prefill** (Mixed-rate grouped WMMA) | **802.1 / 761.4 tok/s** |
| **32K / 64K / 128K Long-Context** (`hot=180`, `--kv-int8`, Tree-8) | Prefill **643.6 / 641.7 / 637.6** · Decode **45.25 / 45.08 / 44.32 tok/s** |
| **256K Long-Context** (`262,144` max, `hot=160`, `--kv-int8`, Tree-8) | Prefill **625.9 tok/s** · Decode **36.17 tok/s** (VRAM 29.53 GiB) |

### GGUF (`Qwen3.8-Flash-Next-UD-Q4_K_XL`, `--kv-int8`)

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

### Qwen4-35B-A3B (`UD-Q4_K_M`, Single R9700 All-Expert Resident)

| Benchmark | Speed / Latency |
| :--- | :--- |
| **4K / 16K Prefill** (`prefill-35b-d2h-elide`) | **976.7 / 971.1 tok/s** |
| **Plain Decode** | **94.6 tok/s** |
| **DFlash2 Adaptive Tree** (`P3` Q5_K/IQ4_XS reuse + `P3-C` GDN Commit, 256/256 exact) | **122.92 tok/s** (EN) + **`P3-C` +5.22% median** (+1.55 to +11.95 tok/s) |

### Multi-Session Batching & Native AMD Runtime (Standalone)

| Benchmark | Speed / Latency |
| :--- | :--- |
| **Multi-Session Batching (`B=4`, 125B EXL3)** | Plain **77.32 tok/s** (+65.3%) · HTTP E2E **61.89 tok/s** (100% exact) |
| **Native AMD Runtime P2 (HCQ Replay, 0 HIP/ROCr deps)** | CPU submit **0.36 / 0.44 µs** · 8060S E2E **8.34 µs** (**2.3×** vs HIP prebuilt graph) |
| **Native AMD Runtime P3 (Cross-GPU SDMA 16 KiB, 0 HIP/ROCr deps)** | 8060S → R9700 **30.10 µs** (**1.91×** vs HIP 57.35 µs, 6/6 SHA-256 exact) |

---

## Build

The build requires the OpenSSL Crypto development library in addition to ROCm.

```bash
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=/opt/rocm/bin/hipcc
cmake --build build -j16
```

---

## Usage Examples

### 1. OpenAI-Compatible Chat + Vision Server (DFlash2 + Japanese Filter + 128K INT8 KV)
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
```bash
UKA_DIRECT_LOAD=1 UKA_GDN_DECODE_FUSE=1 UKA_GDN_DECODE_FUSE_IO=1 \
UKA_TREE_SPEC=1 UKA_TREE_NODES=8 UKA_TREE_EVICT=1 UKA_TREE_EVICT_COMPACT=1 \
./build/uka \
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
- This repository contains **engine code only**; model and drafter weights are not included (`models/` is gitignored).
- Some published 125B speculative decoding benchmarks use an **unpublished custom fine-tuned DFlash2 drafter** (further distilled from the 125B target on Japanese, coding, and general long-form distributions for ~200K steps, yielding roughly **+5–6% average / +6–12% Japanese** decode throughput over the stock public DFlash2 checkpoint while keeping 100% bit-exact greedy target parity).
- With public DFlash2 weights, exact acceptance length and `tok/s` will differ, though lossless greedy output parity is identical.

### HTTP Server Security Notice
- The built-in HTTP server (`--server`) is intended for **local development and trusted LAN use only** (default bind `127.0.0.1`, no authentication). Do **not** expose it directly to the public internet.

### Benchmark Scripts (`gpu-run` Wrapper)
- Some helper scripts under `scripts/` and `tools/` invoke `gpu-run`, a local GPU lease wrapper used on the author's multi-agent development machine. On standard environments, run the underlying `./build/uka ...` or `ctest` commands directly without `gpu-run`.

## License, Attributions & References
- **License**: [Apache License 2.0](LICENSE)
- **Third-Party Attributions**: [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)
- **Papers & Technical References**: [REFERENCES.md](REFERENCES.md)
