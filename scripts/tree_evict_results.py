#!/usr/bin/env python3
"""Summarize raw tree calibration samples or the four-way CLI ablation."""

import argparse
import collections
import json
import pathlib
import re
import statistics


CONTEXTS = range(0, 8193, 1024)
NODES = (4, 6, 8)
MODES = ("fixed4", "fixed6", "fixed8", "evict")
MARKER = b"\n\n=== Uka Stats ===\n"


def calibration(source):
    samples = collections.defaultdict(list)
    for line in source.read_text().splitlines():
        if line.startswith("TREE_CALIB "):
            _, context, nodes, verify, round_time = line.split()
            samples[int(context), int(nodes)].append((float(verify), float(round_time)))

    rows = []
    for context in CONTEXTS:
        verify_ms, round_ms = [], []
        for nodes in NODES:
            trials = samples[context, nodes]
            if len(trials) != 20 or any(not 0 < v <= r for v, r in trials):
                raise ValueError(f"Invalid calibration samples for context={context}, N={nodes}")
            verify, round_time = map(statistics.median, zip(*trials))
            verify_ms.append(round(verify, 6))
            round_ms.append(round(round_time, 6))
        rows.append(dict(context=context, verify_ms=verify_ms, round_ms=round_ms))
    return dict(nodes=NODES, warmup_rounds=5, measured_rounds=20, rows=rows)


def ablation(source):
    prompt_names = sorted(path.stem for path in (source / MODES[0]).glob("*.txt"))
    if len(prompt_names) != 8:
        raise ValueError("Expected eight prompts")
    totals = {mode: dict(tokens=0, seconds=0.0) for mode in MODES}
    results = []
    for prompt in prompt_names:
        outputs, metrics = {}, {}
        for mode in MODES:
            content, marker, stats = (source / mode / f"{prompt}.txt").read_bytes().rpartition(MARKER)
            match = re.search(rb"Decode : (\d+) tok in ([\d.]+) s", stats)
            if not marker or not match:
                raise ValueError(f"Missing decode statistics for {mode}/{prompt}")
            tokens, seconds = int(match[1]), float(match[2])
            outputs[mode] = content
            metrics[mode] = dict(tokens=tokens, seconds=seconds)
            if mode == "evict":
                rounds = re.search(rb"EVICT rounds: N=4 (\d+), N=6 (\d+), N=8 (\d+)", stats)
                if not rounds or not any(map(int, rounds.groups())):
                    raise ValueError(f"No EVICT rounds for {prompt}")
                metrics[mode]["rounds_by_nodes"] = list(map(int, rounds.groups()))
            totals[mode]["tokens"] += tokens
            totals[mode]["seconds"] += seconds
        results.append(dict(prompt=prompt, parity=len(set(outputs.values())) == 1, metrics=metrics))
    for total in totals.values():
        total["tokens_per_second"] = total["tokens"] / total["seconds"]
    return dict(prompts=results, totals=totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("calibration", "ablation"))
    parser.add_argument("source", type=pathlib.Path)
    args = parser.parse_args()
    result = calibration(args.source) if args.mode == "calibration" else ablation(args.source)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.mode == "ablation" and any(
        not row["parity"] or any(run["tokens"] != 256 for run in row["metrics"].values())
        for row in result["prompts"]
    ):
        raise SystemExit(1)
