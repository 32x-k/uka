#!/usr/bin/env bash
# GPU validation for the EXL3 CASCADE_EP prefill microbatch pipeline.
# The host side acquires the GPU lease, submits ONE detached gpu-run job, and
# waits with --wait-job.  Inside that job the benchmark binaries run directly
# (--gpu-run none), avoiding nested gpu-run calls.  Strict rounds are
# round-robin: linear/cascade2/cascade4 for round 0, then round 1, and so on.
#
# The strict phase compares generated text byte-exactly while measuring 16K
# plain-prefill speed.  The profile phase writes UKA_PROF=1 breakdowns and
# per-config token-id files, then scripts/cascade_ep_aggregate.py checks the
# token IDs byte-exactly and writes aggregate-report.md / aggregate.json.
#
# This script never updates baselines and never passes --write-baseline or
# --i-am-human.  Artifacts default to ${UKA_WORK_DIR:-./work}/cascade-ep-microbatch.
# CPU-side syntax/plan check (does not touch the GPU):
#   DRY_RUN=1 ./scripts/cascade_ep_microbatch_gpu.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

BUILD_DIR=${BUILD_DIR:-${UKA_WORK_DIR:-./work}/cascade-ep-microbatch/build-hip}
UKA_BIN=${UKA_BIN:-$BUILD_DIR/uka}
OUT_ROOT=${OUT_ROOT:-${UKA_WORK_DIR:-./work}/cascade-ep-microbatch/cascade-gpu-validation}
MODEL=${MODEL:-$HOME/models/UD-Q4_K_XL}
EXL3=${EXL3:-$HOME/models/Qwen3.8-Flash-Next-exl3}
REPS=${REPS:-3}
N_TOKENS=${N_TOKENS:-32}
HOT_EXPERTS=${HOT_EXPERTS:-400}
PREFILL_TOKENS=${PREFILL_TOKENS:-16384}
MAX_SEQ=${MAX_SEQ:-16448}
RUN_TIMEOUT=${RUN_TIMEOUT:-1800}
JOB_TIMEOUT=${JOB_TIMEOUT:-3600}
LEASE_MINUTES=${LEASE_MINUTES:-60}
MANAGE_LEASE=${MANAGE_LEASE:-1}
GPU_RUN_MODE=${GPU_RUN_MODE:-all}
CHUNKS=${CHUNKS:-2 4}
DRY_RUN=${DRY_RUN:-0}
PROMPT=${PROMPT:-日本の神話における稲荷神について簡潔に説明してください。}
STAMP=${STAMP:-$(date -u +%Y%m%dT%H%M%SZ)}
OUT_DIR=${OUT_DIR:-$OUT_ROOT/$STAMP}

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
if (( REPS < 1 || LEASE_MINUTES < 1 || LEASE_MINUTES > 180 )); then
    echo "REPS must be positive and LEASE_MINUTES must be in [1,180]" >&2
    exit 2
fi

common_args=(
    --exl3 "$EXL3"
    --bench-prefill "$PREFILL_TOKENS"
    --max-seq "$MAX_SEQ"
    --kv-int8
    --hot-uniform
    --hot-experts "$HOT_EXPERTS"
    --no-save-profile
)

strict_cmd=(
    python3 scripts/uka_strict_bench.py
    --bin "$UKA_BIN"
    --model "$MODEL"
    --configs linear
    --config "linear | UKA_PF_CASCADE_CHUNKS=0 |"
    --baseline linear
    --prompts P1
    --n-tokens "$N_TOKENS"
    --temp 0
    --seed 42
    --common-args "${common_args[*]}"
    --env HSA_USERPTR_FOR_PAGED_MEM=0
    --gpu-run none
    --run-timeout "$RUN_TIMEOUT"
)
for n in $CHUNKS; do
    strict_cmd+=(--config "cascade${n} | UKA_PF_CASCADE_CHUNKS=${n} |")
done

run_profile() {
    local name=$1
    local cascade_env=$2
    local extra=()
    if [[ -n $cascade_env ]]; then
        extra+=(UKA_PF_CASCADE_CHUNKS="$cascade_env")
    fi
    echo "[cascade-profile] $name start"
    env UKA_PROF=1 HSA_USERPTR_FOR_PAGED_MEM=0 "${extra[@]}" \
        "$UKA_BIN" -m "$MODEL" "${common_args[@]}" \
        -p "$PROMPT" -n "$N_TOKENS" --temp 0 --seed 42 \
        --token-ids-out "$OUT_DIR/token-ids-$name.txt" \
        >"$OUT_DIR/profile-$name.log" 2>&1
    echo "[cascade-profile] $name done"
}

run_inside_gpu_job() {
    mkdir -p "$OUT_DIR"
    for ((round = 0; round < REPS; ++round)); do
        echo "[cascade-round] $round start"
        "${strict_cmd[@]}" --reps 1 --out "$OUT_DIR/round$round"
        echo "[cascade-round] $round done"
    done

    run_profile linear 0
    for n in $CHUNKS; do
        run_profile "cascade${n}" "$n"
    done

    python3 scripts/cascade_ep_aggregate.py "$OUT_DIR" "$CHUNKS"
    echo "[cascade-validation] complete"
}

if [[ ${CASCADE_INNER:-0} == 1 ]]; then
    run_inside_gpu_job
    exit 0
fi

if [[ $DRY_RUN == 1 ]]; then
    echo "[dry-run] strict output directory: $OUT_DIR"
    echo "[dry-run] one outer detached job would run this inner strict round command:"
    printf '%q ' "${strict_cmd[@]}" --reps 1 --out "$OUT_DIR/round0"
    printf '\n'
    echo "[dry-run] profile/token-id commands: linear plus cascade chunks: $CHUNKS"
    echo "[dry-run] aggregate: python3 scripts/cascade_ep_aggregate.py '$OUT_DIR' '$CHUNKS'"
    echo "[dry-run] outer job: gpu-run $GPU_RUN_MODE --detach --timeout $JOB_TIMEOUT --idle-max 14400 -- env CASCADE_INNER=1 ... bash $ROOT/scripts/cascade_ep_microbatch_gpu.sh"
    exit 0
fi

mkdir -p "$OUT_DIR"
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

job_env=(
    env CASCADE_INNER=1
    OUT_DIR="$OUT_DIR"
    UKA_BIN="$UKA_BIN"
    MODEL="$MODEL"
    EXL3="$EXL3"
    REPS="$REPS"
    N_TOKENS="$N_TOKENS"
    HOT_EXPERTS="$HOT_EXPERTS"
    PREFILL_TOKENS="$PREFILL_TOKENS"
    MAX_SEQ="$MAX_SEQ"
    RUN_TIMEOUT="$RUN_TIMEOUT"
    CHUNKS="$CHUNKS"
    PROMPT="$PROMPT"
)

echo "[cascade] submitting detached validation job; output: $OUT_DIR"
if ! job=$(gpu-run "$GPU_RUN_MODE" --detach --timeout "$JOB_TIMEOUT" --idle-max 14400 -- \
        "${job_env[@]}" bash "$ROOT/scripts/cascade_ep_microbatch_gpu.sh"); then
    echo "[cascade] gpu-run submission failed" >&2
    exit 75
fi
echo "$job" >"$OUT_DIR/job.id"
echo "[cascade] job ID: $job"

while true; do
    wait_rc=0
    gpu-run --wait-job "$job" --max 240 || wait_rc=$?
    if (( wait_rc == 0 )); then
        break
    fi
    if (( wait_rc != 3 )); then
        echo "[cascade] validation job failed rc=$wait_rc" >&2
        exit "$wait_rc"
    fi
done

echo "[cascade] strict rounds: $OUT_DIR/round*/report.md"
echo "[cascade] aggregate: $OUT_DIR/aggregate-report.md"
echo "[cascade] machine rows: $OUT_DIR/aggregate.json"
echo "[cascade] UKA_PROF logs: $OUT_DIR/profile-*.log"
echo "[cascade] gpu-run log: $ROOT/.gpu-run/$job.log"
