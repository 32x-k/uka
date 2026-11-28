#!/usr/bin/env python3
"""Analyze expert re-firing across prefill chunks from --expert-trace CSV.

For each layer, computes how many of chunk N's active experts were already
active in chunk N-1 (re-fire rate), and how many are new. High re-fire rate
means a persistent per-layer resident set could replace per-chunk hot/cold
repartitioning.
"""
import csv
import sys
from collections import defaultdict

def main(path):
    # layer -> list of (chunk_start, set_of_active_eids)
    by_layer = defaultdict(list)
    with open(path) as f:
        r = csv.reader(f)
        header = next(r)
        for row in r:
            if not row or row[0] != 'prefill':
                continue
            pos, T, layer = int(row[1]), int(row[2]), int(row[3])
            eids = set(int(x) for x in row[8].split(';') if x)
            by_layer[layer].append((pos, eids))

    for layer in sorted(by_layer):
        chunks = sorted(by_layer[layer])
        if len(chunks) < 2:
            continue
        union = set()
        print(f"layer {layer}:")
        prev = None
        tot_active, tot_refire = 0, 0
        for i, (pos, eids) in enumerate(chunks):
            union |= eids
            if prev is not None:
                refire = len(eids & prev)
                new = len(eids - prev)
                tot_active += len(eids)
                tot_refire += refire
                print(f"  chunk@{pos}: active={len(eids)} refire={refire} new={new} refire_rate={refire/len(eids):.2f}")
            else:
                print(f"  chunk@{pos}: active={len(eids)} (first)")
            prev = eids
        if tot_active:
            print(f"  summary: union={len(union)} avg_refire_rate={tot_refire/tot_active:.2f}")

if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'expert_trace.csv')
