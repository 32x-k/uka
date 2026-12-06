#!/usr/bin/env bash
set -u

# Run from the P4 worktree under an all-GPU lease:
# gpu-run all -- /path/to/work/native-gpu-runtime/p4/gpu-run-p4c.sh
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ -x "$script_dir/build-hip/uka-p4-kernel-parity" ]]; then
  artifacts="$script_dir"
else
  artifacts=${P4_DIR:-/path/to/work/native-gpu-runtime/p4}
fi

binary=${P4C_PARITY_BIN:-$artifacts/build-hip/uka-p4-kernel-parity}
manifest=${P4C_MANIFEST:-$artifacts/build-native/p4-hsaco/manifest.tsv}
iterations=${1:-${P4C_ITERATIONS:-8}}
run_dir=$(mktemp -d "$artifacts/p4c-gpu.XXXXXXXX")
summary="$run_dir/summary.txt"
rc=0

if [[ ! -x "$binary" ]]; then
  echo "missing P4c parity binary: $binary" >&2
  exit 1
fi
if [[ ! -s "$manifest" ]]; then
  echo "missing P4 HSACO manifest: $manifest" >&2
  exit 1
fi

echo "GPU results: $run_dir"
: > "$summary"

for arch in gfx1201 gfx1151; do
  report="$run_dir/$arch.report.txt"
  log="$run_dir/$arch.log"
  echo "BEGIN p4c-parity $arch"
  result=0
  timeout --kill-after=5s 180s "$binary" "$arch" "$manifest" "$report" \
      "$iterations" > "$log" 2>&1 || result=$?
  echo "END p4c-parity $arch rc=$result"
  if (( result == 0 )) && grep -qx 'result=pass' "$report"; then
    cases=$(sed -n 's/^passed_cases=//p' "$report")
    echo "$arch parity=pass cases=$cases report=$report" | tee -a "$summary"
    sed -n '/^case=/,/^parity=pass$/p' "$report" | sed -n 's/^case=/  case=/p; s/^hip_sha256=/  hip_sha256=/p; s/^native_sha256=/  native_sha256=/p' | tee -a "$summary"
  else
    echo "$arch parity=fail rc=$result log=$log report=$report" | tee -a "$summary"
    rc=1
  fi
done

cat "$summary"
exit "$rc"
