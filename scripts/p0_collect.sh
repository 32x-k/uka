#!/usr/bin/env bash
set -euo pipefail

# Run through gpu-run all from the repository root after p0_build.py.
work=${1:?usage: scripts/p0_collect.sh WORK MODEL DFLASH2 routing|micro|counters|raw-counters}
model=${2:?model directory required}
draft=${3:?DFlash2 directory required}
mode=${4:?collection mode required}
export TMPDIR="$work"

case "$mode" in
routing)
    export HSA_USERPTR_FOR_PAGED_MEM=0 UKA_PIN_CHUNKS=4 UKA_PLE_RAM_COPY=0
    export UKA_HOT_PROFILE="$PWD/uka-check-baseline/hot_profile.frozen"
    for domain in code ja en; do
        case "$domain" in
            code) prompt='Write a Python function that merges overlapping intervals. Include type hints, examples, and edge cases.' ;;
            ja) prompt='日本語で、初めて家庭菜園を始める人に向けて、土づくりから収穫までを具体的に説明してください。' ;;
            en) prompt='Explain how a city can reduce flood risk. Compare three practical approaches and give concrete examples.' ;;
        esac
        for m in 1 4 6 8; do
            args=()
            if (( m > 1 )); then args=(--dflash2 "$draft" --tree-spec "$m"); fi
            stem="$work/route-$domain-$m"
            printf 'Routing %s M=%d\n' "$domain" "$m"
            rtk bypass "$work/p0-uka" --exl3 "$model" --kv-int8 --temp 0 \
                --hot-uniform --hot-experts 400 -n 64 -p "$prompt" "${args[@]}" \
                > "$stem.out" 2> "$stem.log"
        done
    done
    ;;
micro)
    rtk bypass "$work/p0-micro" rtt 500 > "$work/rtt.log"
    for arch in gfx1201 gfx1151; do
        rtk bypass "$work/p0-micro" gemm "$model" "$arch" 500 > "$work/gemm-$arch.log"
    done
    ;;
counters)
    rocprof=/opt/rocm/bin/rocprofv3
    cd "$work"
    rtk bypass "$rocprof" --list-avail > "$work/counter-availability.log" 2>&1
    for arch in gfx1201 gfx1151; do
        rtk bypass "$rocprof" --kernel-trace --pmc SQ_WAVES_sum VALUInsts L2CacheHit LDSBankConflict \
            --output-format csv --output-directory "$work/counters-$arch" \
            -- "$work/p0-micro" gemm "$model" "$arch" 3 profile \
            > "$work/counters-$arch.log" 2>&1
    done
    ;;
raw-counters)
    cd "$work"
    rtk bypass /opt/rocm/bin/rocprofv3 --kernel-trace --pmc SQ_INSTS_VALU SQ_INSTS_LDS SQ_WAVES_sum \
        --output-format csv --output-directory "$work/counters-raw-gfx1201" \
        -- "$work/p0-micro" gemm "$model" gfx1201 3 profile > "$work/counters-raw-gfx1201.log" 2>&1
    ;;
*) exit 2 ;;
esac
