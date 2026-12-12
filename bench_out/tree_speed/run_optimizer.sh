#!/bin/bash
# Phase-1.5 (CPU): build the optimized hot-expert profile from the collected
# trace. Snapshots the original profile first for reproducibility; writes the
# optimized profile to the engine's hardcoded path AND archives a copy here.
set -eu
cd "$(dirname "$0")/../.."
TS=bench_out/tree_speed
PROF=qwen38_hot.bin

if [ ! -f "$TS/qwen38_hot.orig.bin" ]; then
  cp "$PROF" "$TS/qwen38_hot.orig.bin"
  echo "snapshotted original profile -> $TS/qwen38_hot.orig.bin"
fi
python3 scripts/optimize_hot_profile.py \
  --trace "$TS/trace_all.csv" \
  --orig  "$TS/qwen38_hot.orig.bin" \
  --out   "$PROF" \
  --n-layers 48 --n-experts 512 --hot-per-layer 165 --k-used 10
cp "$PROF" "$TS/qwen38_hot.optimized.bin"
echo "archived optimized profile -> $TS/qwen38_hot.optimized.bin"
