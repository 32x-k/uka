#!/usr/bin/env bash
# GPU validation for the opt-in EXL3 CASCADE_EP prefill microbatch pipeline.
# Runs only when the GPU lane is free.  The strict phase compares generated
# text byte-exactly (default linear/ASAP vs UKA_PF_CASCADE_CHUNKS=2/4) while
# measuring 16K plain-prefill speed.  The profile phase then repeats one run
# per cell with UKA_PROF=1 because uka_strict_bench.py intentionally forbids
# profiling noise in benchmark cells.
#
# This script never updates baselines and never passes --write-baseline or
# --i-am-human.  Artifacts default to /path/to/work/cascade-ep-microbatch.
#
# Required model paths have repository-machine defaults; override MODEL,
# EXL3, UKA_BIN, OUT_ROOT, REPS, HOT_EXPERTS, or CHUNKS as needed.
# Example CPU-side check (does not touch the GPU):
#   DRY_RUN=1 ./scripts/cascade_ep_microbatch_gpu.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

BUILD_DIR=${BUILD_DIR:-/path/to/work/cascade-ep-microbatch/build-hip}
UKA_BIN=${UKA_BIN:-$BUILD_DIR/uka}
OUT_ROOT=${OUT_ROOT:-/path/to/work/cascade-ep-microbatch/cascade-gpu-validation}
MODEL=${MODEL:-/path/to/docs/Strata-data/models/UD-Q4_K_XL}
EXL3=${EXL3:-/path/to/models/Qwen3.8-Flash-Next-exl3}
REPS=${REPS:-2}
N_TOKENS=${N_TOKENS:-32}
HOT_EXPERTS=${HOT_EXPERTS:-400}
PREFILL_TOKENS=${PREFILL_TOKENS:-16384}
MAX_SEQ=${MAX_SEQ:-16448}
RUN_TIMEOUT=${RUN_TIMEOUT:-1800}
LEASE_MINUTES=${LEASE_MINUTES:-60}
MANAGE_LEASE=${MANAGE_LEASE:-1}
GPU_RUN_MODE=${GPU_RUN_MODE:-all}
CHUNKS=${CHUNKS:-2 4}
DRY_RUN=${DRY_RUN:-0}

if [[ ! -x $UKA_BIN ]]; then
    echo "missing uka binary: $UKA_BIN" >&2
    echo "build first: cmake --build $BUILD_DIR -j16" >&2
    exit 2
fi
if [[ ! -d $MODEL || ! -d $EXL3 ]]; then
    echo "model path missing (override MODEL/EXL3):" >&2
    echo "  MODEL=$MODEL" >&2
    echo "  EXL3=$EXL3" >&2
    exit 2
fi
if (( LEASE_MINUTES < 1 || LEASE_MINUTES > 180 )); then
    echo "LEASE_MINUTES must be in [1,180]" >&2
    exit 2
fi

STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT_DIR=$OUT_ROOT/$STAMP
mkdir -p "$OUT_DIR"

common_args=(
    --exl3 "$EXL3"
    --bench-prefill "$PREFILL_TOKENS"
    --max-seq "$MAX_SEQ"
    --kv-int8
    --hot-uniform
    --hot-experts "$HOT_EXPERTS"
    --no-save-profile
)

cmd=(
    python3 scripts/uka_strict_bench.py
    --bin "$UKA_BIN"
    --model "$MODEL"
    --configs linear
    --baseline linear
    --prompts P1
    --n-tokens "$N_TOKENS"
    --reps "$REPS"
    --temp 0
    --seed 42
    --common-args "${common_args[*]}"
    --env HSA_USERPTR_FOR_PAGED_MEM=0
    --gpu-run "$GPU_RUN_MODE"
    --run-timeout "$RUN_TIMEOUT"
    --out "$OUT_DIR"
)
for n in $CHUNKS; do
    cmd+=(--config "cascade${n} | UKA_PF_CASCADE_CHUNKS=${n} |")
done
if [[ $DRY_RUN == 1 ]]; then
    cmd+=(--dry-run)
fi

profile_cmd() {
    local name=$1
    local cascade_env=$2
    local log=$OUT_DIR/profile-${name}.log
    local env_prefix=(env UKA_PROF=1 HSA_USERPTR_FOR_PAGED_MEM=0)
    if [[ -n $cascade_env ]]; then
        env_prefix+=(UKA_PF_CASCADE_CHUNKS="$cascade_env")
    fi
    local run=(
        gpu-run "$GPU_RUN_MODE" --timeout "$RUN_TIMEOUT" --
        "${env_prefix[@]}"
        "$UKA_BIN"
        -m "$MODEL"
        "${common_args[@]}"
        -p "日本の神話における稲荷神について簡潔に説明してください。"
        -n 1
        --temp 0
        --seed 42
    )
    if [[ $DRY_RUN == 1 ]]; then
        printf '[dry-run] profile %s: ' "$name"
        printf '%q ' "${run[@]}"
        printf '> %q 2>&1\n' "$log"
    else
        echo "[cascade] profiling $name -> $log"
        "${run[@]}" >"$log" 2>&1
    fi
}

if [[ $DRY_RUN == 1 ]]; then
    echo "[dry-run] strict output directory: $OUT_DIR"
    "${cmd[@]}"
    profile_cmd legacy ""
    for n in $CHUNKS; do
        profile_cmd "cascade${n}" "$n"
    done
    exit 0
fi

lease_acquired=0
if [[ $MANAGE_LEASE == 1 ]]; then
    echo "[cascade] acquiring GPU lease: $GPU_RUN_MODE for ${LEASE_MINUTES} min"
    lease_rc=0
    lease_out=$(gpu-run --lease "$GPU_RUN_MODE" --for "$LEASE_MINUTES" --queue 2>&1) || lease_rc=$?
    echo "$lease_out"
    if (( lease_rc != 0 )); then
        ticket=$(sed -n 's/.*LEASE_TICKET \([A-Za-z0-9_-]\+\).*/\1/p' <<<"$lease_out")
        ticket=${ticket%%$'\n'*}
        if [[ -z $ticket ]]; then
            echo "[cascade] GPU lease rejected; retry when free (no job was started)" >&2
            exit 75
        fi
        while true; do
            if gpu-run --lease-wait "$ticket" --max 240; then
                break
            fi
            wait_rc=$?
            if (( wait_rc != 3 )); then
                echo "[cascade] GPU lease wait failed rc=$wait_rc" >&2
                exit "$wait_rc"
            fi
        done
    fi
    lease_acquired=1
    trap 'if [[ $lease_acquired == 1 ]]; then gpu-run --release >/dev/null 2>&1 || true; fi' EXIT
fi

echo "[cascade] strict A/B output: $OUT_DIR"
"${cmd[@]}"

profile_cmd legacy ""
for n in $CHUNKS; do
    profile_cmd "cascade${n}" "$n"
done

echo "[cascade] strict report: $OUT_DIR/report.md"
echo "[cascade] machine rows: $OUT_DIR/runs.jsonl"
echo "[cascade] UKA_PROF logs: $OUT_DIR/profile-*.log"
