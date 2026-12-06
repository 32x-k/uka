# Gluon & LLVM / ATT Kernel Research Notes

- **Date**: 2026-12-06
- **Scope**: Empirical kernel-level performance audit on AMD R9700 (`gfx1201`) and Radeon 8060S (`gfx1151`) using profiler-free HIP Graph timing, ATT (`rocprofv3 --att`), PMC counters, and ISA/MIR inspection.
- **Terminology**: `P0–P3` denote internal research phases (`P0` environment audit, `P1` bring-up / quick A/B, `P2` ATT/ISA root-cause analysis, `P3` production prototype & E2E validation). `GO` / `NO-GO` indicate whether an optimization met strict lossless (bit-exact greedy parity) and profiler-free speedup gates.

## 1. Confirmed Findings (Reusable Knowledge)

### A. Why `gcn-iterative-minreg` Regressed UKA_Q8 GEMV (+33.0% HIP Graph / +51.8% P1 wall-clock on `gfx1151`)
- Default LLVM issued 4× 128-bit input loads ahead of the first FMA (`vmcnt(5)` / `vmcnt(4)`, VGPR=35, spill=0), overlapping loads with FMA.
- `gcn-iterative-minreg` shrank VGPR `35 -> 20` (still spill=0) by reusing `v[16:19]` across the 4 loads, forcing `vmcnt(0)` before each FMA.
- **Evidence**: DRAM read requests were identical (`2,249`), but warm ATT VMEM wait cycles jumped **`4,263 -> 7,854` (+84%)**, PMC `SQ_WAIT_CNT_VMVS` rose **+58.5%**, and profiler-free HIP Graph replay regressed **+33.0%** (`2.563 -> 3.409 µs`).
- **Lesson**: Reducing VGPR count when spill=0 can destroy intra-wave memory-level parallelism (load-to-use hiding) and hurt performance sharply, especially on smaller grids.

### B. Measurement Pitfall: Profiler Trace Gain Disappearing in Profiler-Free HIP Graph Replay
- On `gfx1151` `rows2`, `gcn-max-memory-clause` showed **-14.0%** (`39.841 -> 34.281 µs`) in `--kernel-trace --hip-trace`, yet **profiler-free HIP Graph replay showed zero gain** (`35.335 vs 35.361 µs`).
- **Rule**: Never accept/reject a kernel optimization based on profiler-instrumented traces alone; always validate with profiler-free HIP Graph and E2E measurements.

### C. Tooling Status on `gfx1201` (R9700) & `gfx1151` (8060S)
- **Gluon**: Works on both GPUs (`vector-add` bit-exact PASS, 6 `kernel.asm` artifacts dumped). Do NOT run Gluon directly under ATT (LLVM option duplicate registration crash); dump HSACO first and profile via HIP/Native.
- **ATT (`rocprofv3 --att`)**: Works and decodes on both `gfx1201` and `gfx1151` under HIP.
- **PMC (`rocprofv3`)**: Works on `gfx1151`; on `gfx1201` non-wave events returned `0` (do not interpret as zero traffic/stalls).

## 2. Q8 GEMV Audit Scope (`P2`)
- **P3 NO-GO is strictly scoped to the 3 audited Q8 GEMV kernels** (`rows2`, `small_rows4`, `control`). Do **NOT** generalize LLVM scheduler failure to Gluon or direct LLVM intervention as a whole.

## 3. Low-Batch Speculative Verify MoE (`P2-B` & `P3`)
- **125B EXL3 Verify (`gmoe_prep`, 2.18bpw & Vemloir 4.05bpw mixed)**: **NO-GO**. Already reuses Trellis decode across up to 8 rows with spill=0. Expanding to 1×16 regressed +6.7–8.5%. Vemloir 4.05bpw slowdown vs 2.18bpw is DRAM read/VMEM wait (+3% VALU only), not decode inefficiency.
- **35B GGUF `Q4_K` (`grouped_routed_gate_up`)**: **NO-GO**. Already shares unpacked blocks; empty-CTA elimination yielded <=3.77%.
- **35B GGUF `Q5_K` / `IQ4_XS` (`grouped_routed_gate_up`)**: **GO → Shipped (`8dd4699`, merged to `main`)**.
  - Root cause found via ATT/PMC/ISA: unpacked weights were recomputed inside the per-row loop.
  - Fix: reuse unpacked weights across 2–4 routed rows preserving exact K-order, FP32 FMA, wave reduction, and SwiGLU.
  - Result: VALU **-68%** (`140.95M -> 45.18M`), LDS **-69%** (`8.02M -> 2.51M`), kernel **-27.7% to -55.8%**, Qwen4-35B-A3B Adaptive Tree E2E **119.79 -> 122.92 tok/s (+3.14 tok/s EN, +1.07 tok/s JP)**, 256/256 bit-exact parity.

## 4. GDN Verify & Commit (`P2-C` & `P3-C`)
- **GDN Commit (register-resident state across accepted path, single final writeback)**: **GO → Shipped (`43d0c85`, merged to `main`)**.
  - Profiler-free HIP Graph speedup at `B=16`, 5 accepted nodes: **125B EXL3** R9700 **-23.6%** / 8060S **-56.7%**; **35B GGUF** R9700 **-65.0%** / 8060S **-50.6%**.
  - Guarded by `accepted_nodes >= 3` (avoiding 2-node +8.2% regression on R9700 EXL3).
  - E2E result: **+5.22% median (+1.55 to +11.95 tok/s)** on Qwen4-35B-A3B and **+1.25% median (+0.30 to +1.12 tok/s)** on 125B EXL3, 48/48 state/conv parity and 10/10 E2E 256/256 bit-exact parity.
- **GDN Verify parent-state cache**: **NO-GO** (no consistent gain).
- **TreeWY strict replacement**: **NO-GO** (not bit-exact with sequential path).

## 5. EXL3 Trellis Dequant + WMMA Audit (`P2-D`)
- **Low-batch Verify `dot2` → WMMA replacement**: **NO-GO** (1.9–6.4× slower at `B=2/4/8`; accumulation order differs from `dot2`).
- **Prefill `gmoe_gemm_gu` on `gfx1151` (8060S)**: Lane-structured decode + LDS stride 18 cut kernel time **`730–775 -> 342–367 µs` (~2.1×)**, VALU **-74%**, LDS bank conflict **`50% -> 20–21%`** with 100% bitwise identical output (candidate for HIP prefill optimization).
