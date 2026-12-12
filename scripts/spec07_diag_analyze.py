#!/usr/bin/env python3
"""Aggregate SPEC-07 TREE_DIAG JSONL records."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

DOMAINS = {
    "code": ("p1_code_explain", "p2_code_refactor", "p3_code_bugfind", "p4_code_extend"),
    "ja": ("p5_ja_chat", "p6_ja_chat"),
    "en": ("p7_en_reason", "p8_en_reason"),
}


def prompt_from_path(path: Path) -> str:
    name = path.name
    for prompt in sorted({p for prompts in DOMAINS.values() for p in prompts}, key=len, reverse=True):
        if f"__{prompt}__" in name:
            return prompt
    return "unknown"


def domain_for(prompt: str) -> str:
    for domain, prompts in DOMAINS.items():
        if prompt in prompts:
            return domain
    return "unknown"


def empty_depth():
    return {"opportunities": 0, "accepted": 0, "rank_hist": Counter(),
            "failure_rank_hist": Counter(), "gold_prob_sum": 0.0}


def aggregate(records: list[dict]) -> dict:
    out = {}
    rounds = len(records)
    selected = Counter(int(r.get("selected_nodes", 0)) for r in records)
    evicted = [r for r in records if int(r.get("selected_nodes", 0)) < 8]
    false_rows = [r for r in records if r.get("false_evict")]
    false_evicted = [r for r in evicted if r.get("false_evict")]
    out["rounds"] = rounds
    out["selected_hist"] = {str(k): selected[k] for k in sorted(selected)}
    out["mean_selected_n"] = (sum(int(r.get("selected_nodes", 0)) for r in records) / rounds) if rounds else 0.0
    out["false_evict_per_all_rounds"] = len(false_rows) / rounds if rounds else 0.0
    out["false_evict_per_evicted_rounds"] = len(false_evicted) / len(evicted) if evicted else 0.0
    out["evicted_rounds"] = len(evicted)
    out["false_evict_rounds"] = len(false_rows)
    out["false_evict_depth_hist"] = dict(sorted(Counter(int(r.get("false_evict_depth", -1)) for r in false_rows).items()))
    for key in ("accepted_drafts", "oracle_accepted", "selected_expected", "oracle_expected", "step_ms"):
        vals = [float(r.get(key, 0.0)) for r in records]
        out[f"mean_{key}"] = statistics.fmean(vals) if vals else 0.0
    out["mean_oracle_minus_actual_acceptance"] = out["mean_oracle_accepted"] - out["mean_accepted_drafts"]
    out["mean_oracle_minus_selected_expected"] = out["mean_oracle_expected"] - out["mean_selected_expected"]
    acceptance_delta = Counter(int(r.get("oracle_accepted", 0)) - int(r.get("accepted_drafts", 0)) for r in records)
    out["oracle_minus_actual_acceptance_hist"] = dict(sorted(acceptance_delta.items()))
    out["oracle_better_rounds"] = sum(c for d, c in acceptance_delta.items() if d > 0)
    out["oracle_worse_rounds"] = sum(c for d, c in acceptance_delta.items() if d < 0)

    depths = defaultdict(empty_depth)
    for r in records:
        if r.get("fallback"):
            continue
        for event in r.get("depth_events", []):
            depth = int(event.get("depth", 0))
            if not 1 <= depth <= 7:
                continue
            row = depths[depth]
            row["opportunities"] += 1
            row["accepted"] += 1 if event.get("accepted") else 0
            rank = int(event.get("gold_rank", -1))
            row["rank_hist"][str(rank)] += 1
            row["gold_prob_sum"] += float(event.get("gold_prob", 0.0))
            if not event.get("accepted"):
                row["failure_rank_hist"][str(rank)] += 1
    depth_out = {}
    for depth in range(1, 8):
        row = depths[depth]
        opp = row["opportunities"]
        depth_out[str(depth)] = {
            "opportunities": opp,
            "accepted": row["accepted"],
            "acceptance_rate": row["accepted"] / opp if opp else 0.0,
            "mean_gold_prob": row["gold_prob_sum"] / opp if opp else 0.0,
            "gold_rank_hist": dict(sorted(row["rank_hist"].items(), key=lambda kv: int(kv[0]))),
            "first_failure_rank_hist": dict(sorted(row["failure_rank_hist"].items(), key=lambda kv: int(kv[0]))),
        }
    out["depths"] = depth_out
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path, help="benchmark output directory or diag JSONL file")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if args.source.is_dir():
        paths = sorted(args.source.glob("runs/*.diag.jsonl"))
    else:
        paths = [args.source]
    if not paths:
        print(f"no diagnostic files under {args.source}", file=sys.stderr)
        return 2

    records = []
    for path in paths:
        prompt = prompt_from_path(path)
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            row["_prompt"] = prompt
            row["_domain"] = domain_for(prompt)
            row["_file"] = str(path)
            records.append(row)
    result = {"files": [str(p) for p in paths], "record_count": len(records), "overall": aggregate(records),
              "by_prompt": {}, "by_domain": {}}
    for prompt in sorted({r["_prompt"] for r in records}):
        result["by_prompt"][prompt] = aggregate([r for r in records if r["_prompt"] == prompt])
    for domain in sorted({r["_domain"] for r in records}):
        result["by_domain"][domain] = aggregate([r for r in records if r["_domain"] == domain])

    out_path = args.out or (args.source if args.source.is_dir() else args.source.parent) / "diag_summary.json"
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    overall = result["overall"]
    print(f"records={len(records)} mean_N={overall['mean_selected_n']:.3f} "
          f"false/all={100*overall['false_evict_per_all_rounds']:.2f}% "
          f"false/evicted={100*overall['false_evict_per_evicted_rounds']:.2f}% "
          f"oracle-acc-delta={overall['mean_oracle_minus_actual_acceptance']:+.3f}")
    print("depth acceptance:")
    for depth, row in overall["depths"].items():
        print(f"  {depth}: {row['accepted']}/{row['opportunities']} "
              f"({100*row['acceptance_rate']:.1f}%) failure-ranks={row['first_failure_rank_hist']}")
    print(f"summary: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
