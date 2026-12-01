# DFlash2 EVICT tree budgets

Set `UKA_TREE_EVICT=1` with EXL3, DFlash2, and greedy decoding. The engine
draws one block of draft marginals per round, builds the existing DForkTree
proposals for budgets 4, 6, and 8, and chooses the greatest estimated
`(1 + sum of non-root reach probabilities) / round_ms`. Each reach estimate
multiplies the parent's reach by the current DFlash2 marginal for the child
token, using a conditional-independence approximation. The estimator ignores
acceptance history. The LUT uses linear interpolation between context lengths
and the endpoint values outside the calibrated range. Ties favor the smaller
budget. The selected tree goes through the existing target verifier and
accepted-path commit.

## Calibration

The [measured LUT](tree_evict_lut.json) uses Qwen3.8-Flash-Next EXL3 and DFlash2
on R9700 + 8060S with INT8 KV, uniform hot placement at 360 experts per layer,
and the frozen profile shipped in this repository. Calibration and ablation
use the same configuration. The 400-expert configuration exhausted VRAM
during prefill at the first nonzero context length.

Use `--calibrate-tree-evict --max-seq 8448` with `--kv-int8 --temp 0
--hot-uniform --hot-experts 360` and the target and DFlash2 model paths.
The calibration prefill repeats the first ablation prompt to build an 8K
sequence, extends it in 1K chunks, and times the same context and anchor
for all three budgets at each point. It rotates the order of the budgets,
discards five warmup rounds per budget and context, and records 20 measured
rounds per budget and context. The 0-token point uses the first prompt token
as the anchor. The verify measurement covers the synchronous target verifier.
The round cost used in selection covers a seven-position draft, one tree
build, and target verify. The accepted-path commit cost and the CPU work of
comparing the three proposals are excluded from the calibration and included
in the end-to-end decode timings.

Aggregate the saved output with
`python3 scripts/tree_evict_results.py calibration CALIBRATION_STDOUT`.
The executable uses the round-cost columns from the resulting JSON via
`include/uka/tree_evict_lut.hpp`.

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

## GPU results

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
