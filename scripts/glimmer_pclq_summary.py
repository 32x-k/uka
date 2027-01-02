"""Validate trial records and summarize one GPU's full schedule."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

from glimmer_pclq_bench import boundary_weights, completed, schedule


def summarize(folders, card, dest):
    if len({boundary_weights(folder) for folder in folders}) != 1:
        raise ValueError("expected one set of boundary weights")
    order = schedule(card, 2048, 1048576)
    ref, records = {}, []
    for folder in folders:
        batch = completed(folder, order, len(records), ref)
        if card == 2:
            for row in batch:
                name = f"{row['trial']}-{row['prompt']}.memory.json"
                usage = json.loads((folder / name).read_text())
                if usage["vram_peak_B"] != int(row["peak_B"]) or usage["hip_stage_max_GiB"] <= 0:
                    raise ValueError("inconsistent UMA measurements")
                row.update(hip_stage_max_GiB=usage["hip_stage_max_GiB"],
                           gtt_peak_B=usage["gtt_peak_B"])
        records.extend(batch)
    if len(records) != len(order):
        raise ValueError(f"only {len(records)} / {len(order)} records")
    if card == 1 and any(int(row["peak_B"]) > 31 * 2**30 for row in records):
        raise ValueError("R9700 VRAM limit")
    label = "gfx1201" if card == 1 else "gfx1151"
    if boundary_weights(folders[0]) is not None:
        label += "-bf16"
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / f"{label}-trials.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=records[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    with (dest / f"{label}.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        metrics = ["prefill_tps", "decode_replay_tps", "ttft_s"]
        extra = ["hip_stage_max_GiB", "gtt_peak_GiB"] if card == 2 else []
        writer.writerow(["prompt", "n", *metrics, "vram_peak_GiB", *extra])
        for n in sorted(ref):
            rows = [r for r in records if int(r["prompt"]) == n]
            values = [round(median(float(r[k]) for r in rows), 5) for k in metrics]
            peak = max(int(r["peak_B"]) for r in rows) / 2**30
            other = []
            if card == 2:
                gtt = [r["gtt_peak_B"] for r in rows if r["gtt_peak_B"] is not None]
                other = [max(r["hip_stage_max_GiB"] for r in rows),
                         round(max(gtt) / 2**30, 5) if gtt else ""]
            writer.writerow([n, len(rows), *values, round(peak, 5), *other])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--card", choices=[1, 2], type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("folders", nargs="+", type=Path)
    args = parser.parse_args()
    summarize(args.folders, args.card, args.out)
