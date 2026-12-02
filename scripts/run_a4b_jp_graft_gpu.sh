#!/usr/bin/env bash
# GPU validation for the A4B Japanese trigram/suffix graft.
# Runs the strict 8-prompt lossless harness with:
#   linear            greedy target baseline (parity reference)
#   tree_base         DForkTree without the graft
#   tree_jp_graft     DForkTree + UKA_TREE_JP_GRAFT=1
# Artifacts stay under /path/to/work by default. This script does not
# update baselines and never passes --write-baseline / --i-am-human.
set -euo pipefail

cd "$(dirname "$0")/.."

BUILD_DIR=${BUILD_DIR:-/path/to/work/dflash2-a4-jp-graft/build}
UKA_BIN=${UKA_BIN:-$BUILD_DIR/uka}
OUT_ROOT=${OUT_ROOT:-/path/to/work/dflash2-a4-jp-graft/a4b-gpu-validation}
MODEL=${MODEL:-/path/to/docs/Strata-data/models/UD-Q4_K_XL}
EXL3=${EXL3:-/path/to/models/Qwen3.8-Flash-Next-exl3}
DFLASH2=${DFLASH2:-/path/to/projects/uka/models/dflash2}
TREE_NODES=${TREE_NODES:-16}
N_TOKENS=${N_TOKENS:-256}
REPS=${REPS:-2}
LEASE_MINUTES=${LEASE_MINUTES:-60}
RUN_TIMEOUT=${RUN_TIMEOUT:-1200}
MANAGE_LEASE=${MANAGE_LEASE:-1}
GPU_RUN_MODE=${GPU_RUN_MODE:-all}
HOT_EXPERTS=${HOT_EXPERTS:-400}
WIDTH=${UKA_TREE_JP_GRAFT_WIDTH:-1}
MAX_NODES=${UKA_TREE_JP_GRAFT_MAX_NODES:-4}
MIN_COUNT=${UKA_TREE_JP_GRAFT_MIN_COUNT:-1}
QSCALE=${UKA_TREE_JP_GRAFT_QSCALE:-1.0}
STATIC_QSCALE=${UKA_TREE_JP_GRAFT_STATIC_QSCALE:-0.5}
STATIC_TRIGGER=${UKA_TREE_JP_GRAFT_STATIC_TRIGGER:-0.5}
DRY_RUN=${DRY_RUN:-0}

if [[ ! -x $UKA_BIN ]]; then
    echo "missing uka binary: $UKA_BIN" >&2
    echo "build first: cmake --build $BUILD_DIR -j16" >&2
    exit 2
fi
if [[ ! -d $MODEL || ! -d $EXL3 || ! -d $DFLASH2 ]]; then
    echo "model path missing (override MODEL/EXL3/DFLASH2):" >&2
    echo "  MODEL=$MODEL" >&2
    echo "  EXL3=$EXL3" >&2
    echo "  DFLASH2=$DFLASH2" >&2
    exit 2
fi
if (( LEASE_MINUTES < 1 || LEASE_MINUTES > 180 )); then
    echo "LEASE_MINUTES must be in [1,180]" >&2
    exit 2
fi

mkdir -p "$OUT_ROOT"
PROMPTS_FILE=${PROMPTS_FILE:-$OUT_ROOT/prompts.tsv}
if [[ ! -f $PROMPTS_FILE ]]; then
    cat > "$PROMPTS_FILE" <<'EOF'
p1_code_explain	Explain in detail how a copy-on-write B-tree works, including node splits, path copying, crash recovery, and a concise example.
p2_code_refactor	Refactor this Python function for clarity and explain every change: def score(xs): r=[]; for x in xs: if x%2==0: r.append(x*x); else: r.append(x); return sum(r)/len(r) if len(r)>0 else 0
p3_code_bugfind	Find and explain the concurrency bugs in this design: a worker thread appends results to a shared vector while a reader thread scans it once per second; then propose a corrected implementation in detail.
p4_code_extend	Extend a small command-line todo application design with recurring tasks, undo, and JSON persistence. Provide data structures, edge cases, and example code.
p5_ja_chat	週末に一日だけ使えるとき、家計簿アプリを改善するとしたら、優先順位、実装手順、確認方法を詳しく教えてください。
p6_ja_chat	最近、分散メモを取る習慣を始めたいです。続けやすい書式、振り返り方、失敗しやすい点と対策を具体的に教えてください。
p7_en_reason	A warehouse has three conveyor lines with different capacities and failure rates. Explain how to compare two scheduling policies using a small discrete-event simulation, including metrics and pitfalls.
p8_en_reason	A database migration must preserve zero-downtime reads and writes. Reason through a dual-write and backfill plan, compare it with change-data-capture, and give a rollback strategy.
EOF
fi

STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT_DIR=$OUT_ROOT/$STAMP
mkdir -p "$OUT_DIR"
cp "$PROMPTS_FILE" "$OUT_DIR/prompts.tsv"

lease_acquired=0
if [[ $DRY_RUN != 1 && $MANAGE_LEASE == 1 ]]; then
    echo "[a4b] acquiring GPU lease: all for ${LEASE_MINUTES} min"
    lease_out=$(gpu-run --lease all --for "$LEASE_MINUTES" --queue 2>&1) || lease_rc=$?
    lease_rc=${lease_rc:-0}
    echo "$lease_out"
    if (( lease_rc != 0 )); then
        ticket=$(sed -n 's/.*LEASE_TICKET \([A-Za-z0-9_-]\+\).*/\1/p' <<<"$lease_out" | head -1)
        if [[ -z $ticket ]]; then
            echo "[a4b] GPU lease rejected; retry when free (no job was started)" >&2
            exit 75
        fi
        while true; do
            if gpu-run --lease-wait "$ticket" --max 240; then
                break
            fi
            wait_rc=$?
            if (( wait_rc != 3 )); then
                echo "[a4b] GPU lease wait failed rc=$wait_rc" >&2
                exit "$wait_rc"
            fi
        done
    fi
    lease_acquired=1
    trap 'if [[ $lease_acquired == 1 ]]; then gpu-run --release >/dev/null 2>&1 || true; fi' EXIT
fi

common_args=(
    --exl3 "$EXL3"
    --hot-uniform
    --hot-experts "$HOT_EXPERTS"
    --kv-int8
    --no-save-profile
    --max-seq 4096
)
base_spec="tree_base | UKA_TREE_PRECAPTURE=1 | --dflash2 {dflash2} --tree-spec $TREE_NODES"
graft_env="UKA_TREE_PRECAPTURE=1 UKA_TREE_JP_GRAFT=1 UKA_TREE_JP_GRAFT_WIDTH=$WIDTH UKA_TREE_JP_GRAFT_MAX_NODES=$MAX_NODES UKA_TREE_JP_GRAFT_MIN_COUNT=$MIN_COUNT UKA_TREE_JP_GRAFT_QSCALE=$QSCALE UKA_TREE_JP_GRAFT_STATIC_QSCALE=$STATIC_QSCALE UKA_TREE_JP_GRAFT_STATIC_TRIGGER=$STATIC_TRIGGER"
graft_spec="tree_jp_graft | $graft_env | --dflash2 {dflash2} --tree-spec $TREE_NODES"

cmd=(
    python3 scripts/uka_strict_bench.py
    --bin "$UKA_BIN"
    --model "$MODEL"
    --configs linear
    --config "$base_spec"
    --config "$graft_spec"
    --baseline linear
    --dflash2-dir "$DFLASH2"
    --prompts-file "$OUT_DIR/prompts.tsv"
    --n-tokens "$N_TOKENS"
    --reps "$REPS"
    --temp 0
    --seed 42
    --common-args "${common_args[*]}"
    --env UKA_BANDIT_SPEC=0
    --gpu-run "$GPU_RUN_MODE"
    --run-timeout "$RUN_TIMEOUT"
    --out "$OUT_DIR"
)

if [[ $DRY_RUN == 1 ]]; then
    cmd+=(--dry-run)
    "${cmd[@]}"
    exit 0
fi

echo "[a4b] strict bench output: $OUT_DIR"
set +e
"${cmd[@]}" > "$OUT_DIR/driver.log" 2>&1
bench_rc=$?
set -e
cat "$OUT_DIR/driver.log"

python3 - "$OUT_DIR" <<'PY'
import json
import statistics
import sys
from pathlib import Path

out = Path(sys.argv[1])
runs = []
with (out / "runs.jsonl").open(encoding="utf-8") as f:
    for line in f:
        runs.append(json.loads(line))
report = json.loads((out / "report.json").read_text(encoding="utf-8"))
prompts = list(report["meta"]["prompts"])
ja = [p for p in prompts if p.startswith(("p5", "p6"))]
configs = ["tree_base", "tree_jp_graft"]

def rows(scope):
    result = {}
    for cfg in configs:
        rs = [r for r in runs if r["ok"] and r["config"] == cfg and r["prompt"] in scope]
        tok = sum(int(r.get("decode_tok") or 0) for r in rs)
        sec = sum(float(r.get("decode_s") or 0.0) for r in rs)
        avg_step = [float(r["avg_tok_step"]) for r in rs if r.get("avg_tok_step") is not None]
        drafts = sum(int(r.get("drafts") or 0) for r in rs)
        acc = sum(int(r.get("accepted") or 0) for r in rs)
        result[cfg] = {
            "tok_s": tok / sec if sec > 0 else 0.0,
            "avg_tok_step": statistics.mean(avg_step) if avg_step else 0.0,
            "accept_pct": 100.0 * acc / drafts if drafts else 0.0,
            "runs": len(rs),
        }
    return result

print("\n# A4B focused summary")
print("| scope | config | runs | weighted tok/s | mean tok/step | accepted/drafts |")
print("| :--- | :--- | ---: | ---: | ---: | ---: |")
for label, scope in (("p5/p6 Japanese", ja), ("all 8 prompts", prompts)):
    ag = rows(scope)
    for cfg in configs:
        r = ag[cfg]
        print(f"| {label} | {cfg} | {r['runs']} | {r['tok_s']:.2f} | "
              f"{r['avg_tok_step']:.3f} | {r['accept_pct']:.2f}% |")
    b, g = ag["tree_base"], ag["tree_jp_graft"]
    if b["tok_s"] > 0:
        print(f"| {label} | graft/base throughput | - | "
              f"{100.0 * g['tok_s'] / b['tok_s']:.2f}% | "
              f"{g['avg_tok_step'] - b['avg_tok_step']:+.3f} tok | "
              f"{g['accept_pct'] - b['accept_pct']:+.2f} pt |")

parity = []
for prompt, per_cfg in report["gates"].items():
    status = per_cfg.get("tree_jp_graft", {}).get("parity", ["MISSING"])[0]
    parity.append((prompt, status))
passed = sum(status == "PASS" for _, status in parity)
print(f"\nA4B_LOSSLESS {passed}/{len(parity)}")
for prompt, status in parity:
    print(f"  {prompt}: {status}")
print(f"A4B_SUMMARY_JSON {out}/report.json")
PY

exit "$bench_rc"
