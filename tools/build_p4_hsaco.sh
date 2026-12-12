#!/bin/bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: $0 OUT_DIR [JOBS]" >&2
  exit 2
fi
out=$1
jobs=${2:-$(nproc)}
hipcc=${HIPCC:-/opt/rocm/bin/hipcc}
bundler=${CLANG_OFFLOAD_BUNDLER:-/opt/rocm/lib/llvm/bin/clang-offload-bundler}

mkdir -p "$out"
manifest="$out/manifest.tsv"
: > "$manifest"

compile_one() {
  local source=$1 arch=$2
  local base=${source##*/}
  base=${base%.hip}
  local stem="$out/${base}.${arch}"
  local extra=()
  if [[ $base == mix_wave32 ]]; then
    extra=(-mno-wavefrontsize64 -ffp-contract=off)
  fi
  "$hipcc" "${extra[@]}" -std=c++23 -O3 -DNDEBUG -fno-exceptions \
    -Wno-unused-parameter -Wno-unused-result -Wno-unused-value \
    -DUKA_RDNA4_NT_WEIGHTS=1 -DUKA_RDNA4_NT_QSA_KV=1 \
    -mcode-object-version=5 -fuse-cuid=none \
    --offload-arch="$arch" --cuda-device-only -x hip -Iinclude \
    -c "$source" -o "$stem.bundle" >"$stem.compile.log" 2>&1
  "$bundler" --type=o \
    --targets="hipv4-amdgcn-amd-amdhsa--$arch,host-x86_64-unknown-linux-gnu-" \
    --input="$stem.bundle" \
    --output="$stem.hsaco" --output=/dev/null --unbundle \
    >"$stem.unbundle.log" 2>&1
  test -s "$stem.hsaco"
}
export -f compile_one
export out hipcc bundler

for arch in gfx1201 gfx1151; do
  sources=()
  for source in src/kernels/*.hip; do
    if [[ $source != src/kernels/mix_wave32.hip || $arch == gfx1201 ]]; then
      sources+=("$source")
    fi
  done
  printf '%s\n' "${sources[@]}" | \
    xargs -P "$jobs" -I{} bash -c 'compile_one "$1" "$2"' _ {} "$arch"
  for source in "${sources[@]}"; do
    base=${source##*/}
    base=${base%.hip}
    printf '%s\t%s\t%s\n' "$arch" "$source" "$out/${base}.${arch}.hsaco" >> "$manifest"
  done
done

printf 'generated %s HSACO artifacts; manifest: %s\n' \
  "$(( $(wc -l < "$manifest") ))" "$manifest"
