#!/usr/bin/env python3
"""Summarize raw tree calibration samples or CLI ablation results."""

import argparse
import collections
import json
import pathlib
import re
import statistics


CONTEXTS = range(0, 8193, 1024)
LONG_CONTEXTS = (16384, 32768, 65536, 131072)
NODES = (4, 6, 8)
COMPACT_NODES = (2, 4, 6, 8)
COMPACT_MODES = ("fixed8", "evict", "evict_compact")
WIDE_NODES = (2, 4, 6, 8, 10, 12)
WIDE_MODES = ("fixed8", "evict", "evict_wide")
MODES = ("fixed4", "fixed6", "fixed8", "evict")
MARKER = b"\n\n=== Uka Stats ===\n"


def calibration(source, budgets=NODES, contexts=CONTEXTS):
    samples = collections.defaultdict(list)
    for line in source.read_text().splitlines():
        if line.startswith("TREE_CALIB "):
            _, context, nodes, verify, round_time = line.split()
            samples[int(context), int(nodes)].append((float(verify), float(round_time)))

    rows = []
    for context in contexts:
        verify_ms, round_ms = [], []
        for nodes in budgets:
            trials = samples[context, nodes]
            if len(trials) != 20 or any(not 0 < v <= r for v, r in trials):
                raise ValueError(f"Invalid calibration samples for context={context}, N={nodes}")
            verify, round_time = map(statistics.median, zip(*trials))
            verify_ms.append(round(verify, 6))
            round_ms.append(round(round_time, 6))
        rows.append(dict(context=context, verify_ms=verify_ms, round_ms=round_ms))
    return dict(nodes=budgets, warmup_rounds=5, measured_rounds=20, rows=rows)


def ablation(source, modes=MODES):
    prompt_names = sorted(path.stem for path in (source / modes[0]).glob("*.txt"))
    if len(prompt_names) != 8:
        raise ValueError("Expected eight prompts")
    totals = {mode: dict(tokens=0, seconds=0.0) for mode in modes}
    results = []
    for prompt in prompt_names:
        outputs, metrics = {}, {}
        for mode in modes:
            content, marker, stats = (source / mode / f"{prompt}.txt").read_bytes().rpartition(MARKER)
            match = re.search(rb"Decode : (\d+) tok in ([\d.]+) s", stats)
            if not marker or not match:
                raise ValueError(f"Missing decode statistics for {mode}/{prompt}")
            tokens, seconds = int(match[1]), float(match[2])
            outputs[mode] = content
            metrics[mode] = dict(tokens=tokens, seconds=seconds)
            if mode.startswith("evict"):
                budgets = {
                    "evict": NODES,
                    "evict_compact": COMPACT_NODES,
                    "evict_wide": WIDE_NODES,
                }[mode]
                rounds_line = re.search(rb"^EVICT rounds: (.+)$", stats, re.MULTILINE)
                rounds = re.findall(rb"N=(\d+) (\d+)", rounds_line[1]) if rounds_line else []
                if tuple(int(n) for n, _ in rounds) != budgets or not any(int(c) for _, c in rounds):
                    raise ValueError(f"Invalid EVICT rounds for {mode}/{prompt}")
                counts = [int(count) for _, count in rounds]
                metrics[mode]["rounds_by_nodes"] = counts
                if modes != MODES:
                    combined = totals[mode].setdefault("rounds_by_nodes", dict.fromkeys(budgets, 0))
                    for n, count in zip(budgets, counts):
                        combined[n] += count
            totals[mode]["tokens"] += tokens
            totals[mode]["seconds"] += seconds
        results.append(dict(prompt=prompt, parity=len(set(outputs.values())) == 1, metrics=metrics))
    for total in totals.values():
        total["tokens_per_second"] = total["tokens"] / total["seconds"]
        if "rounds_by_nodes" in total:
            counts = total["rounds_by_nodes"]
            total["selection_pct"] = {n: 100 * c / sum(counts.values()) for n, c in counts.items()}
    return dict(prompts=results, totals=totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("calibration", "ablation"))
    parser.add_argument("source", type=pathlib.Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--wide", action="store_true", help="use the six-budget calibration or three-arm ablation")
    group.add_argument("--compact", action="store_true", help="use the four-budget calibration or three-arm ablation")
    parser.add_argument("--long-context", type=int, choices=LONG_CONTEXTS,
                        help="last context in a compact long-context calibration")
    args = parser.parse_args()
    if args.long_context and (args.mode != "calibration" or not args.compact):
        parser.error("--long-context requires calibration --compact")
    if args.mode == "calibration":
        budgets = WIDE_NODES if args.wide else COMPACT_NODES if args.compact else NODES
        contexts = CONTEXTS
        if args.long_context:
            contexts = [ctx for ctx in LONG_CONTEXTS if ctx <= args.long_context]
        result = calibration(args.source, budgets, contexts)
    else:
        modes = WIDE_MODES if args.wide else COMPACT_MODES if args.compact else MODES
        result = ablation(args.source, modes)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.mode == "ablation" and any(
        not row["parity"] or any(run["tokens"] != 256 for run in row["metrics"].values())
        for row in result["prompts"]
    ):
        raise SystemExit(1)
