# Repository Rules for Agents & Contributors

## 1. Git Author / Committer Identity
- Always commit using the repository owner's identity:
  - `user.name = 32x-k`
  - `user.email = 59412454+32x-k@users.noreply.github.com`
- Do **NOT** use AI agent identities (e.g., `Codex`, `Devin`, `*@openai.com`, `*@cognition.ai`, `*@localhost`) as Git author/committer.
- `Co-authored-by` trailers are **allowed and encouraged** whenever external code is quoted, adapted, or co-authored by another contributor.

## 2. No Machine-Local Absolute Paths in Tracked Files
- Do **NOT** hardcode machine-local absolute paths (such as `/home/<user>/...` or `/mnt/win/linux-work/...`) in any tracked source files, scripts, tests, or public documentation.
- Use relative paths, environment variables (e.g., `UKA_MODEL_DIR`, `UKA_WORK_DIR`, `$HOME`), or generic placeholders (e.g., `/path/to/models/...`) instead.
- Internal working specs and machine-local notes belong under `docs/internal/` (gitignored).

## 3. Baseline & Release Hygiene
- Never run `--write-baseline`, `--i-am-human`, or `scripts/uka_baseline_approve.py` without explicit human instruction.
- Never merge to `main` without explicit user approval.
- Keep profiler-free verification mandatory for all performance changes.
- **Two-tier quality & determinism gate**:
  - **Scalar reference path & Decode (Plain / MTP / Tree Verify)**: Preserve the scalar reference path unchanged and keep `strict_lossless` (0-ULP / 256/256 bit-exact greedy token parity) mandatory.
  - **Approximate fast Prefill paths (e.g., WMMA / activation quantization)**: Permitted when gated against the untouched scalar reference with all three quantitative gates:
    1. **Self-determinism**: 256/256 exact repeatability across identical runs (no non-deterministic `atomicAdd` reductions).
    2. **Distribution fidelity**: ΔPPL ≤ +0.3% and mean KL divergence ≤ 0.02 nat vs. the scalar reference.
    3. **Long-context accuracy (tiered by scope)**: 0 pp NIAH degradation across the scope-appropriate context length (all changes: 16K; Attention changes: 32K; long-context changes: 128K multi-needle; QSA/GDN changes: 256K; 1M-related changes: 512K; pre-release: 1M full run & OOM check).
    - Also report the legacy `strict_lossless` parity vs. the scalar reference (e.g., `X/256` exact match and first divergence index), plus tail/local error metrics (`KL p95/p99/max`, `Top-1 agreement`, and position-wise KL) as informational metrics alongside the gate verdict.
- **Speed regression & kernel resource guards**:
  - Auto-GO (+5% speedup on primary targets in same-lease profiler-free ABBA) requires no significant regression on other key context lengths or Plain M=1 Decode; 0%–5% gains are preserved as patches for manual review.
  - Keep `Spill = 0 / Scratch = 0` mandatory for auto-GO; exceptional high-gain kernels with minor spill may be preserved as patches for manual review.

## 4. Verification Commands
- Pi cache observer smoke test (Node >= 22.19; uses a local Pi TUI stub and needs no Pi installation, server, or network service):
  - `node --experimental-strip-types extensions/pi-uka-cache-observer/test/smoke.mjs`
- CPU test lanes (run from the configured CMake build directory):
  - `ctest -L cpu-fast --output-on-failure -j4`
  - `ctest -L cpu-integration --output-on-failure -j4`

## 5. Rules for Concluding "Unsupported / Impossible / No API"
Before concluding that a capability is unsupported, impossible, or lacks a public API:
1. Explicitly separate **"not implemented in our current code"** from **"impossible by hardware/OS mechanism"**.
2. Record the exact headers, kernel sources, and official runtime locations inspected, along with the search terms used.
3. Search for existing implementations that achieve the same capability (e.g., `libhsakmt`, ROCm, Linux kernel); if one exists, explain why it cannot be used in our environment—otherwise mark it **"unverified"** rather than **"unsupported"**.
4. Verify that every measured value directly supports the conclusion; never cite metrics from an unrelated mechanism (e.g., DRM userqueue `userq_ip_mask` for a KFD queue).
5. Any conclusion requiring kernel changes or a system reboot must be counter-checked by a separate reviewer before being finalized.
