"""Compare matched, profiler-free Nano Native output files from three builds.

Files use names such as en16384MA1.out (case, variant, one-based block).
Each run also needs a .json record with the placement digest and sampled peaks,
and a .stat file containing (exit_code, peaks). Block zero is warmup.
"""
import argparse
import ast
import hashlib
import json
import math
import random
import re
import statistics as stats
from pathlib import Path


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def interval(values):
    rng = random.Random(46)
    samples = sorted(stats.median(rng.choices(values, k=len(values)))
                     for _ in range(10000))
    return samples[249], samples[9749]


def describe(values):
    return dict(median=stats.median(values), mean=stats.mean(values),
                sd=stats.stdev(values), minimum=min(values), maximum=max(values),
                median_ci95=interval(values))


def read(base, mode, prompt):
    status, peaks = ast.literal_eval(base.with_suffix(".stat").read_text())
    rec = json.loads(base.with_suffix(".json").read_text())
    require(status == 0 and peaks == rec["peak"] and 0 < peaks[0] < 31 * 2**30, base)
    output = base.with_suffix(".out").read_text(errors="replace")
    require(output.count("prompt=- ids=" + prompt + "\n") == 1, base)
    ids = re.findall(r"^ids=((?:[0-9]+,){256})$", output, re.M)
    require(len(ids) == 1 and output.count("\nids=") == 1, base)
    masks = re.findall(r"^placement (\S+) ([01]{512})$", output, re.M)
    require(len(masks) == len(dict(masks)) == 28 + (mode == "M"), base)
    require(sum(bits.count("1") for _, bits in masks) ==
            rec["hot"] == (10287 if mode == "M" else 10301), base)
    digest = hashlib.sha256(json.dumps(masks).encode()).hexdigest()
    require(digest == rec["placement"], base)
    lines = re.findall("^run=0 .*", output, re.M)
    require(len(lines) == 1, base)
    result = dict(re.findall(r"(\w+)=([^ ]+)", lines[0]))
    require(result == rec["result"] and result["finish"] == "length" and
            result["visible_tokens"] == "256" and result["hcp"] == "dispatch", base)
    row = dict(decode=float(result["decode_tps"]), prefill=float(result["prefill_tps"]),
               vram=peaks[0] / 2**30, uma=rec["uma"])
    require(all(math.isfinite(x) and x > 0 for x in row.values()), base)
    if mode == "M":
        accepted = int(result["accepted"])
        rounds = int(result["rounds"])
        row.update(acceptance=accepted / int(result["proposed"]),
                   accepted_per_round=accepted / rounds, rounds=rounds,
                   plain=int(result["plain_steps"]), hcp_fb=int(result["fb"]))
    require(rec["samples"] and all(len(s) == 7 for s in rec["samples"]), base)
    for i, gpu in enumerate(("r9700", "igpu")):
        for j, unit in enumerate(("MHz", "C", "W")):
            row[gpu + "_" + unit] = stats.mean(
                s[1 + 3*i + j] for s in rec["samples"]) / (1e6, 1e3, 1e6)[j]
    return (digest, ids[0]), row


def compare(folder, case, blocks, prompt):
    groups = {v: [] for v in "ABC"}
    reference = None
    for i in range(blocks + 1):
        for variant, rows in groups.items():
            base = folder / f"{case}{variant}{i}"
            key, row = read(base, case[-1], prompt)
            if reference is None:
                reference = key
            require(key == reference, base)
            if i:
                rows.append(row)
    report = dict(case=case, blocks=blocks, placement=reference[0],
                  ids=reference[1], paired_percent={})
    for name, rows in groups.items():
        report[name] = {k: describe([row[k] for row in rows]) for k in rows[0]}
    for v, ref in ("BA", "CA", "CB"):
        changes = [100 * (x["decode"] / y["decode"] - 1)
                   for x, y in zip(groups[v], groups[ref])]
        report["paired_percent"][v + "/" + ref] = describe(changes)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("case")
    parser.add_argument("blocks", type=int, choices=(3, 10))
    parser.add_argument("prompt_ids", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.folder, args.case, args.blocks,
                             args.prompt_ids.read_text()), indent=2))
