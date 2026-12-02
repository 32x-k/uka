# DFlash2 EVICT tree budgets

`UKA_TREE_EVICT` is enabled by default when DForkTree tree speculation is
in use with EXL3, DFlash2, and greedy decoding; set `UKA_TREE_EVICT=0` to
disable adaptive eviction. The default-on policy does not enable tree
speculation by itself, while an explicit `UKA_TREE_EVICT=1` retains the
legacy auto-enable behavior. The engine
draws one block of draft marginals per round, builds the existing DForkTree
proposals for compact budgets 2, 4, 6, and 8 by default. Add
`UKA_TREE_EVICT_WIDE=1` to use budgets 2, 4, 6, 8, 10, and 12, or set
`UKA_TREE_EVICT_COMPACT=0` to use the legacy budgets 4, 6, and 8. The engine
chooses the greatest estimated
`(1 + sum of non-root reach probabilities) / round_ms`. Each reach estimate
multiplies the parent's reach by the current DFlash2 marginal for the child
token, using a conditional-independence approximation. The estimator ignores
acceptance history. The LUT uses linear interpolation between context lengths
and the endpoint values outside the calibrated range. Ties favor the smaller
budget. The selected tree goes through the existing target verifier and
accepted-path commit.

`UKA_TREE_EVICT_ALLOW_N1` is enabled by default and prepends an N=1 fallback
to the candidate sets. N=1 has an expected acceptance of exactly one token
and is charged the context-dependent Plain M=1 decode cost plus the DFlash2
draft cost. When it wins, the round skips tree verification and commits one
token through the full-layer dual-GPU M=1 graph path, including the
hidden-state tap needed by the next DFlash2 draft. Set
`UKA_TREE_EVICT_ALLOW_N1=0` to remove the fallback while leaving the rest of
the candidate sets, pre-captured budgets, calibration, verification, and
output behavior unchanged.

Set `UKA_TREE_SEQUOIA=1` to replace only the tree-shape proposal with the
Sequoia-style asymmetric depth-by-width dynamic program. The DP uses the same
DFlash2 per-position top-k marginals, removes duplicate sibling tokens, keeps
every tree prefix-closed within the candidate budget, and maximizes the same
reach-probability objective. Unset, `0`, or any other value keeps the legacy
DForkTree builder bit-identically. Verification, ancestor masks, rollback, and
accepted-path commit are unchanged.

## Calibration

The [measured LUT](tree_evict_lut.json) uses Qwen3.8-Flash-Next EXL3 and DFlash2
on R9700 + 8060S with INT8 KV. The points through 8K use uniform hot placement
at 360 experts per layer and the frozen profile shipped in this repository.
The short-context ablation uses the same configuration. The 400-expert
configuration exhausted VRAM during prefill at the first nonzero context length.

Use `UKA_TREE_EVICT_WIDE=1` with `--calibrate-tree-evict --max-seq 8448`,
`--kv-int8 --temp 0 --hot-uniform --hot-experts 360`, and the target and DFlash2
model paths.
The calibration prefill repeats the first ablation prompt to build an 8K
sequence, extends it in 1K chunks, and times the same context and anchor
for all six budgets at each point. It rotates the order of the budgets,
discards five warmup rounds per budget and context, and records 20 measured
rounds per budget and context. The 0-token point uses the first prompt token
as the anchor. The verify measurement covers the synchronous target verifier.
The wide LUT round cost covers a shared eleven-position draft, one tree build,
and target verify. The original and compact LUTs cover a seven-position
draft. The calibration excludes accepted-path commit and the CPU work of comparing the
proposals. The end-to-end decode timings include both.

Aggregate the saved output with
`python3 scripts/tree_evict_results.py calibration --wide CALIBRATION_STDOUT`.
Set `UKA_TREE_EVICT_COMPACT=1` instead and pass `--compact` to collect and
aggregate the four-budget LUT. The executable uses the round-cost columns
in `include/uka/tree_evict_lut.hpp`.

For the compact long-context points, set `UKA_TREE_EVICT_COMPACT=1` and
`UKA_TREE_EVICT=0` with
`--calibrate-tree-evict --bench-prefill 131072 --max-seq 131080`,
`--kv-int8 --temp 0 --hot-uniform --hot-experts 320`, and the same frozen
profile. Use a long prompt with `-p`. This measures 16K, 32K, 64K and 128K
with the same rotation and sample counts as the short grid. The sequence
capacity includes eight slots for verification after the final prefill.
Run `python3 scripts/tree_evict_results.py calibration --compact --long-context 131072 CALIBRATION_STDOUT`
to aggregate the four points.

## Ablation

Run the eight specified prompts with `-n 256` and the same model and sampling
flags as calibration. Use `--tree-spec 4`, `--tree-spec 6`, or `--tree-spec 8`
for fixed budgets, and `UKA_TREE_EVICT=1` for the adaptive arm. Use
`UKA_TREE_PRECAPTURE=1` on the fixed arms to pre-capture draft graphs before
the decode timer, matching adaptive initialization.

Save each CLI stdout to `RUN_DIR/{fixed4,fixed6,fixed8,evict}/PROMPT.txt`.
`python3 scripts/tree_evict_results.py ablation RUN_DIR` compares the
generated sections byte for byte and divides the total emitted tokens by the
sum of the measured decode wall times for each arm.

For the three-arm comparison, run fixed `--tree-spec 8` with
`UKA_TREE_EVICT=0`, legacy adaptive with `UKA_TREE_EVICT=1`, and wide
adaptive with both `UKA_TREE_EVICT=1` and `UKA_TREE_EVICT_WIDE=1`. Use
`UKA_TREE_PRECAPTURE=1` on the fixed arm. Save stdout to
`RUN_DIR/{fixed8,evict,evict_wide}/PROMPT.txt` and pass `--wide` to the
ablation summarizer. For the compact comparison, save that arm under
`evict_compact` and pass `--compact`. Both reports include the selection
ratios by budget.

## Original GPU results

Calibration job `5af3f998c9a03a94791ef8e5c0c894a8`. Ablation job
`a261e5fb2c0b6ca40eaf62b4bdd39c97`. All 32 runs generated 256 tokens.

| Prompt | Fixed N=4 | Fixed N=6 | Fixed N=8 | EVICT | Byte parity |
|---|---:|---:|---:|---:|---|
| `p1_code_explain` | 64.48 | 67.51 | 64.97 | 67.17 | PASS |
| `p2_code_refactor` | 74.31 | 84.60 | 90.11 | 92.89 | PASS |
| `p3_code_bugfind` | 71.53 | 72.36 | 72.13 | 76.62 | PASS |
| `p4_code_extend` | 70.31 | 71.67 | 71.39 | 72.38 | PASS |
| `p5_ja_chat` | 54.46 | 52.73 | 53.41 | 55.70 | PASS |
| `p6_ja_chat` | 50.32 | 47.55 | 45.32 | 49.01 | PASS |
| `p7_en_reason` | 75.76 | 78.05 | 83.74 | 83.55 | PASS |
| `p8_en_reason` | 78.87 | 82.58 | 82.00 | 89.98 | PASS |
| **Combined tok/s** | 65.96 | 67.04 | 67.07 | 70.20 | PASS (8/8) |

EVICT selected N=4 in 330 rounds, N=6 in 106 rounds, and N=8 in 163 rounds.
Its combined throughput was 4.68% higher than fixed N=8.

## Six-budget GPU results

Calibration job `9a42423d45112fe8644bf4b543428705`. Ablation job
`377f45f4da985fb77fe7986e29476feb`. Every run generated 256 tokens.

| Prompt | Fixed N=8 | EVICT {4,6,8} | EVICT {2,4,6,8,10,12} | Byte parity |
|---|---:|---:|---:|---|
| `p1_code_explain` | 65.62 | 67.80 | 63.67 | PASS |
| `p2_code_refactor` | 90.52 | 91.10 | 83.93 | PASS |
| `p3_code_bugfind` | 72.62 | 76.58 | 71.01 | PASS |
| `p4_code_extend` | 71.55 | 72.21 | 64.88 | PASS |
| `p5_ja_chat` | 53.61 | 55.64 | 52.95 | PASS |
| `p6_ja_chat` | 43.14 | 49.00 | 45.98 | PASS |
| `p7_en_reason` | 85.42 | 84.49 | 74.77 | PASS |
| `p8_en_reason` | 83.41 | 91.46 | 77.06 | PASS |
| **Combined tok/s** | 66.91 | 70.31 | 64.46 | PASS (8/8) |

The six-budget mode was 8.32% slower than the original adaptive mode. It
selected N=2 in 46 rounds (7.82%), N=4 in 239 (40.65%), N=6 in 93 (15.82%),
and N=8 in 210 (35.71%). N=10 and N=12 were never selected. Their calibrated
round medians were about twice the N=8 medians at every measured context.

Fixed N=2, N=10, and N=12 also matched fixed N=8 at 256 tokens on
`p1_code_explain`. They completed 144, 61, and 60 full-width verification
rounds, respectively. The GDN and QSA/PLE kernel oracle tests included
N=2, 6, 10, and 12.

## Four-budget GPU results

Calibration job `4b6e13132b1d448f3f827c4e53290f5b`. Ablation job
`b380117c1a991112ca0731f32e1c6a66`. The four-budget and original modes
alternated execution order across the eight prompts and each produced 256
tokens that matched the existing fixed N=8 output byte for byte.

The four-budget mode reached 70.56 tok/s versus 70.16 tok/s for the original
mode in the paired run (+0.57%). It selected N=2 in 46 rounds (7.69%), N=4 in
279 (46.66%), N=6 in 94 (15.72%), and N=8 in 179 (29.93%). On the two Japanese
chat prompts, throughput rose from 54.91 to 56.98 tok/s and from 48.97 to
50.20 tok/s. The four-budget set was the fastest in this ablation. Enable it
with `UKA_TREE_EVICT=1 UKA_TREE_EVICT_COMPACT=1`.

## Long-context compact GPU results

The calibration used a code-corpus prompt from the generate benchmark.
Calibration job `6957f4dab873255c4e22b63c0affc46b`. Decode jobs
`b880f5eb3ec99b2fe22f0d5550f7f71f` and
`9d31aaad0cc54160d6e016e6a950fc21`. The decode prompts use the generate
benchmark corpus and code investigation task. The 64K prompt also requests
a direct answer and a patch to keep the completion within the measurement
range. Both prompts use greedy decode with 320 hot experts and a 131,072-token
capacity. Adaptive throughput pools tokens and decode time across two runs
per mode with reversed execution order. Fixed N=8 ran once per prompt.

| Context tokens | Generated tokens per run | 8K clamp tok/s | Extended LUT tok/s | Change | Fixed N=8 tok/s |
|---:|---:|---:|---:|---:|---:|
| 31,564 | 173 | 56.67 | 56.89 | +0.38% | 51.47 |
| 64,160 | 256 | 40.69 | 42.21 | +3.73% | 32.33 |

| Context tokens | 8K clamp N=2 / 4 / 6 / 8 (%) | Extended LUT N=2 / 4 / 6 / 8 (%) |
|---:|---:|---:|
| 31,564 | 2.27 / 22.73 / 13.64 / 61.36 | 4.17 / 50.00 / 6.25 / 39.58 |
| 64,160 | 10.42 / 61.46 / 12.50 / 15.62 | 29.13 / 59.22 / 10.68 / 0.97 |

All three modes produced identical output bytes and token IDs within each
prompt. CPU and GPU tests in scope passed. GPU test job
`55a633a987a94ec8ef2b709f2e0cf6fe`.
