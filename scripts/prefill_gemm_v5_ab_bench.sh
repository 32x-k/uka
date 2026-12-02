#!/usr/bin/env bash
# GPU-free preparation script: run this only when the GPU lease lane is free.
# It uses scripts/uka_strict_bench.py to compare UKA_PF_GEMM_V5=0 vs UKA_PF_GEMM_V5=1
# with byte-exact generated-text parity, determinism, full-length, and env gates.
#
# Required env:
#   EXL3_DIR   path to Qwen3.8-Flash-Next EXL3 checkpoint
# Optional env:
#   UKA_BIN    built binary (default: /path/to/work/prefill-v5-gemm/build/uka)
#   MODEL_DIR  GGUF directory (default: /path/to/docs/Strata-data/models/UD-Q4_K_XL)
#   OUT_DIR    report directory (default: /path/to/work/prefill-v5-gemm/pfv5-strict-bench)
#   REPS       repetitions per cell (default: 2)
#   HOT_EXPERTS hot-expert slots (default: 400)
#
# Example:
#   EXL3_DIR=/path/to/Qwen3.8-Flash-Next-exl3 ./scripts/prefill_gemm_v5_ab_bench.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UKA_BIN="${UKA_BIN:-/path/to/work/prefill-v5-gemm/build/uka}"
MODEL_DIR="${MODEL_DIR:-/path/to/docs/Strata-data/models/UD-Q4_K_XL}"
OUT_DIR="${OUT_DIR:-/path/to/work/prefill-v5-gemm/pfv5-strict-bench}"
EXL3_DIR="${EXL3_DIR:-}"
REPS="${REPS:-2}"
HOT_EXPERTS="${HOT_EXPERTS:-400}"

if [[ -z "$EXL3_DIR" ]]; then
    echo "error: set EXL3_DIR=/path/to/Qwen3.8-Flash-Next-exl3" >&2
    exit 2
fi
if [[ ! -x "$UKA_BIN" ]]; then
    echo "error: uka binary not executable: $UKA_BIN" >&2
    exit 2
fi

mkdir -p "$OUT_DIR"

python3 "$ROOT/scripts/uka_strict_bench.py" \
    --bin "$UKA_BIN" \
    --model "$MODEL_DIR" \
    --config "pfv5_off | UKA_PF_GEMM_V5=0 |" \
    --config "pfv5 | UKA_PF_GEMM_V5=1 |" \
    --baseline pfv5_off \
    --prompts P1 \
    --n-tokens 32 \
    --reps "$REPS" \
    --temp 0 \
    --seed 42 \
    --common-args "--exl3 $EXL3_DIR --bench-prefill 16384 --max-seq 16448 --kv-int8 --hot-uniform --hot-experts $HOT_EXPERTS --no-save-profile" \
    --env HSA_USERPTR_FOR_PAGED_MEM=0 \
    --gpu-run all \
    --run-timeout 1800 \
    --out "$OUT_DIR"

echo "strict A/B report: $OUT_DIR/report.md"
echo "machine-readable rows: $OUT_DIR/runs.jsonl"
