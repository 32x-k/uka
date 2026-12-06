#!/bin/bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"

out=${1:-build/p2-hsaco}
hipcc=${HIPCC:-/opt/rocm/bin/hipcc}
bundler=${CLANG_OFFLOAD_BUNDLER:-/opt/rocm/llvm/bin/clang-offload-bundler}

mkdir -p "$out"
for arch in gfx1201 gfx1151; do
  "$hipcc" -O3 -DNDEBUG -mcode-object-version=5 -fuse-cuid=none \
    --offload-arch="$arch" --cuda-device-only -c tools/p2_verify_chain.hip \
    -o "$out/$arch.bundle"
  "$bundler" --type=o \
    --targets="hipv4-amdgcn-amd-amdhsa--$arch,host-x86_64-unknown-linux-gnu-" \
    --input="$out/$arch.bundle" \
    --output="$out/$arch.hsaco" --output=/dev/null --unbundle
done
