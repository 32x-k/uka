# uka Detailed Benchmarks

All measurements were collected on the development workstation (**Primary**: AMD Radeon AI PRO R9700 `gfx1201` 32 GiB GDDR6 over OCuLink ~7.2 GB/s, **Helper**: AMD Radeon 8060S Strix Halo `gfx1151` 96 GiB UMA) with strict lossless greedy parity (256/256 exact token-ID match).

---

## 1. 125B MoE — `Vemloir-125B-EXL3-4.05bpw-H8` + Native `NG8` PLE (R9700 + 8060S)

| Condition | Prefill (tok/s) | Decode (tok/s) | Notes |
| :--- | ---: | ---: | :--- |
| Short/Mid Speculative (4bpw EVICT LUT) | 802.1 (4K) / 761.4 (16K) | **59.09** avg (EN 58.49 / JP 50.14 / CODE 68.65) | `--hot-experts 180 --hot-uniform`, 256/256 exact |
| 32K Long-Context (`hot=180`, `--kv-int8`, Tree-8) | 643.6 | **45.25** | Acceptance 3.88, VRAM 28.89 GiB |
| 64K Long-Context (`hot=180`, `--kv-int8`, Tree-8) | 641.7 | **45.08** | Acceptance 3.66, VRAM 29.36 GiB |
| 128K Long-Context (`hot=180`, `--kv-int8`, Tree-8) | 637.6 | **44.32** | Acceptance 3.76, VRAM 30.20 GiB |
| 256K Long-Context (`262,144` max, `hot=160`, `--kv-int8`, Tree-8) | 625.9 | **36.17** | Acceptance 3.63, VRAM 29.53 GiB, RSS 43.18 GiB |
| 32K Non-Speculative Baseline (`hot=180`) | 790.7 | 33.50 | Without speculative decoding |

---

## 2. 125B MoE — `Qwen3.8-Flash-Next-EXL3-2.18bpw` (R9700 + 8060S)

| Condition | Prefill (tok/s) | Decode (tok/s) | Notes |
| :--- | ---: | ---: | :--- |
| Short/Mid Speculative (DForkTree + EVICT) | 1,094.8–1,130.1 (16K) | **70.6–72.5** avg (CODE up to 93.0) | 8-prompt suite, 256/256 exact |
| Non-Speculative Baseline (Dual-GPU HIP Graph) | 1,130.1 (16K) | 45.1–45.8 | Host sync 49 → 1/tok, GraphLaunch 193 → 2/tok |
| 32K (`strata-bench`, `hot=320`, Tree-8) | 853.2 (TTFT 37.00 s) | 80.64 | `UKA_PF_CASCADE_CHUNKS=2` |
| 64K (`strata-bench`, `hot=320`, Tree-8) | 861.1 (TTFT 74.45 s) | 75.70 | `UKA_PF_CASCADE_CHUNKS=2` |
| 128K (`strata-bench`, `hot=320`, Tree-8) | 864.2 (TTFT 148.70 s) | 66.14 | `UKA_PF_CASCADE_CHUNKS=2` |
| Multi-Session Batching (`B=4`, non-speculative) | — | **77.32** (+65.3%) / HTTP E2E **61.89** | 4 concurrent sessions, 100% exact |

---

## 3. 125B MoE — `Qwen3.8-Flash-Next-UD-Q4_K_XL` (GGUF, `--kv-int8`)

| Condition | Speed / Latency |
| :--- | :--- |
| Model Load (125B, warm cache) | **11.9–12.3 s** |
| 2K / 8K / 16K Prefill (unseen text) | **1,584.5 / 1,698.4 / 1,649.9 tok/s** |
| 36K / 128K Prefill (`hot=155` / `hot=150`) | **1,405.0 / 655.8 tok/s** |
| Short Non-Speculative Decode (Rust / JA) | **49.74 / 47.90 tok/s** |
| Short Speculative Decode (MTP Rust / DFlash2 Rust / DFlash2 JA) | **69.42 / 61.71 / 58.98 tok/s** |
| 128K Non-Speculative Decode (`hot=150`) | **31.79 tok/s** |
| Vision Encode (`1414×2000 → 640×896`, 560 tokens) | **621.6 ms** |

---

## 4. 35B MoE — `Qwen4-35B-A3B-UD-Q4_K_M` (Single R9700, All-Expert Resident)

| Condition | Prefill (tok/s) | Decode (tok/s) | Notes |
| :--- | ---: | ---: | :--- |
| DFlash2 Adaptive Tree (EN / JP) | 976.7 (4K) / 971.1 (16K) | **122.92** (EN) + **+5.22%** median (`P3-C`) | `Q5_K`/`IQ4_XS` weight reuse + register-resident GDN Commit, 256/256 exact |
| Non-Speculative Baseline | 957.8 (2K) | 94.6 | Single R9700 |

---

## 5. System & Component Benchmarks

| Component | Speed / Latency |
| :--- | :--- |
| **O(N log N) BPE Tokenizer** (16K / 32K / 128K) | **12.7 ms** (2,680×) / **38.9 ms** (4,793×) / **218.7 ms** (~14,000×) |
| **O_DIRECT Model Loader** (`UKA_DIRECT_LOAD=1`, cold) | **29.4 s** (**3.17×** vs 93.2 s) |
| **Exact-Prefix Checkpoint Reuse** (`UKA_PREFIX_CHECKPOINT=1`) | 16K warm TTFT **601.9 ms** (33.01×) · 64K warm TTFT **1,276.8 ms** (63.22×) |
| **QSA Indexer Wave32 Shuffle** | Decode Top-K **-40.8%**, 32K Decode **+3.6%** |
| **Native AMD Runtime P2** (HCQ Replay, 0 HIP/ROCr deps) | CPU submit **0.36 / 0.44 µs** · 8060S E2E **8.34 µs** (**2.3×** vs HIP prebuilt graph) |
| **Native AMD Runtime P3** (Cross-GPU SDMA 16 KiB, 0 HIP/ROCr deps) | 8060S → R9700 **30.10 µs** (**1.91×** vs HIP 57.35 µs, 6/6 SHA-256 exact) |
