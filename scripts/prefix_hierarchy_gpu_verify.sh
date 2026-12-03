#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# A caller that already holds the lease can submit this entry point as its job.
if [[ ${1:-} == --inside-job ]]; then
    shift
    exec python3 -B "$script_dir/prefix_hierarchy_gpu_verify.py" "$@"
fi
if [[ ${DRY_RUN:-0} == 1 || ${1:-} == --help ]]; then
    exec python3 -B "$script_dir/prefix_hierarchy_gpu_verify.py" "$@"
fi

if gpu-run --lease r9700 --for 60; then
    :
else
    rc=$?
    if [[ $rc != 75 ]]; then exit "$rc"; fi
    ticket=$(gpu-run --lease r9700 --for 60 --queue)
    trap 'gpu-run --release' EXIT
    while true; do
        if gpu-run --lease-wait "$ticket" --max 240; then break
        else
            rc=$?
            if [[ $rc != 3 ]]; then exit "$rc"; fi
        fi
    done
fi
trap 'gpu-run --release' EXIT
job=$(gpu-run r9700 --timeout 14400 --idle-max 3600 --detach -- \
    bash "$script_dir/prefix_hierarchy_gpu_verify.sh" --inside-job "$@")
printf 'Verification job %s (.gpu-run/%s.log)\n' "$job" "$job"
while true; do
    if gpu-run --wait-job "$job" --max 240; then break
    else
        rc=$?
        if [[ $rc != 3 ]]; then exit "$rc"; fi
    fi
done
