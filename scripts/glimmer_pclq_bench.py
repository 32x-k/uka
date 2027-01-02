"""Run inside gpu-run. Record plain greedy parity or independent context sweeps."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import time

from glimmer_pclq_parity import ids as parse_ids

PROMPTS = {
    "en": "Explain in two sentences why ice floats in liquid water.",
    "jp": "日本の首都はどこですか。その都市の名所を一つ挙げて、日本語で短く紹介してください。",
    "code": "Write a Python function called square that returns the square of its argument. Include one assert.",
}
METRICS = re.compile(r"^pclq prompt=(\d+) prefill_s=([\d.]+) ttft_s=([\d.]+) replays=(\d+) replay_s=([\d.]+)$", re.M)


def parse(log, length):
    rows = [line for line in log.splitlines() if line.startswith("pclq prompt=")]
    metrics = METRICS.fullmatch(rows[0]) if len(rows) == 1 else None
    if not metrics:
        raise ValueError("missing, duplicate or malformed timing record")
    n, elapsed, ttft, count, replay = metrics.groups()
    n, count = int(n), int(count)
    elapsed, ttft, replay = map(float, (elapsed, ttft, replay))
    tokens = parse_ids(log, "generated")
    if (n != length or n <= 0 or count != 255 or len(tokens) != 256 or
            not all(math.isfinite(v) and v > 0 for v in (elapsed, ttft, replay)) or
            ttft < elapsed):
        raise ValueError("invalid timing or truncated output")
    return tokens, (n / elapsed, count / replay, ttft)


def run(args, tag, extra):
    path = args.out / (tag + ".log")
    command = [args.binary, "--model", args.base, "--pclq-cache", args.cache,
               "--chunk", "1024", "--max-new", "256", "--pclq-fixed", *extra]
    if args.bf16 is not None:
        command += ["--pclq-bf16", args.bf16]
    sensor = Path(f"/sys/class/drm/card{args.card}/device/mem_info_vram_used")
    gtt = sensor.with_name("mem_info_gtt_used")
    sample_gtt = args.card == 2 and gtt.is_file()
    peak = 0
    gtt_peak = 0
    with path.open("x") as log, subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT) as proc:
        try:
            start = time.monotonic()
            while True:
                value = int(sensor.read_text())
                peak = max(peak, value)
                if sample_gtt:
                    gtt_peak = max(gtt_peak, int(gtt.read_text()))
                if args.card == 1 and value > 31 * 2**30:
                    raise RuntimeError("VRAM limit")
                if time.monotonic() - start > 14400:
                    raise TimeoutError(tag)
                try:
                    rc = proc.wait(timeout=0.02)
                    break
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    if rc != 0:
        raise RuntimeError(f"{tag}: exit {rc}, see {path}")
    if peak <= 0:
        raise RuntimeError("missing VRAM telemetry")
    text = path.read_text()
    if args.card == 2:
        readings = re.findall(r"^vram after (?:model|cache|prefill|decode): used ([0-9.]+)", text, re.M)
        if len(readings) != 4:
            raise ValueError("missing HIP memory reading")
        (args.out / (tag + ".memory.json")).write_text(json.dumps({
            "hip_stage_max_GiB": max(map(float, readings)),
            "vram_peak_B": peak, "gtt_peak_B": gtt_peak if sample_gtt else None,
        }) + "\n")
    return text, peak


def verify(args):
    for name, prompt in PROMPTS.items():
        ref = None
        for mode in ("hybrid", "repeat", "dense"):
            extra = ["--chat", "--reasoning-effort", "low", "--prompt-text", prompt, "--print-text"]
            if mode == "dense":
                extra.append("--pclq-dense")
            log, peak = run(args, name + "-" + mode, extra)
            ids = parse_ids(log, "prompt")
            tokens, _ = parse(log, len(ids))
            if ref is not None and (ids, tokens) != ref:
                raise ValueError(f"{name} {mode} token mismatch")
            ref = ids, tokens
            end = next((i for i, t in enumerate(tokens) if t in (200001, 200008)), None)
            print(name, mode, "input", len(ids), "first EOS", end, "peak_B", peak, flush=True)
        print(name, "256/256", flush=True)


def schedule(card, minimum, maximum):
    """Alternate direction each pass, dropping lengths at their sample limit."""
    counts = [4, 4, 4, 4, 4, 4, 3, 2, 1, 1] if card == 1 else [2, 2, 2, 2]
    sizes = [min(2048 << i, 1048576 - 257) for i in range(len(counts))]
    order = []
    for cycle in range(max(counts)):
        lengths = [n for n, count in zip(sizes, counts)
                   if minimum <= n <= maximum and cycle < count]
        order.extend(reversed(lengths) if cycle % 2 else lengths)
    if not order:
        raise ValueError("empty length range")
    return order


def boundary_weights(folder):
    # Runs predating the metadata file always used INT4 boundaries.
    config = folder / "boundaries.json"
    return json.loads(config.read_text())["bf16"] if config.exists() else None


def completed(folder, order, start, ref):
    """Validate every completed child against its log before continuing."""
    with (folder / "measurements.csv").open() as f:
        rows = list(csv.DictReader(f))
    if not rows or start + len(rows) > len(order):
        raise ValueError("unexpected row count")
    for i, row in enumerate(rows, start):
        n = order[i]
        if int(row["trial"]) != i or int(row["prompt"]) != n or int(row["peak_B"]) <= 0:
            raise ValueError("unexpected trial order or VRAM")
        log = (folder / f"{i}-{n}.log").read_text()
        generated, metrics = parse(log, n)
        digest = hashlib.sha256(json.dumps(generated).encode()).hexdigest()
        if (digest != row["ids_sha256"] or digest != ref.setdefault(n, digest)
                or metrics != tuple(float(row[k]) for k in
                                    ("prefill_tps", "decode_replay_tps", "ttft_s"))):
            raise ValueError("trial does not match its log or previous generation")
    return rows


def sweep(args):
    # Identical prefix, natural text, no truncation of user input.
    seed = subprocess.check_output([args.binary, "--model", args.base, "--tokenize",
        "The river flows east past the old mill. 水は山から海へ流れます。 def double(x): return 2*x\n"],
        text=True).splitlines()[-1]
    ids = list(map(int, seed.split(",")))
    order = schedule(args.card, args.min_tokens, args.max_tokens)
    ref = {}
    start = 0
    if args.previous:
        start = len(completed(args.previous, order, 0, ref))
        if start == len(order):
            raise ValueError("all trials already recorded")
    with (args.out/"measurements.csv").open("x", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["trial","prompt","prefill_tps","decode_replay_tps","ttft_s","peak_B","ids_sha256"])
        for trial, length in enumerate(order[start:], start):
            tokens = [200000] + (ids * (length // len(ids) + 1))[:length-1]
            path = args.out/"input.ids"
            path.write_text(" ".join(map(str, tokens)))
            print("starting", trial, length, flush=True)
            log, peak = run(args, f"{trial}-{length}", ["--prompt-file", path])
            generated, metrics = parse(log, length)
            digest = hashlib.sha256(json.dumps(generated).encode()).hexdigest()
            if ref.setdefault(length, digest) != digest:
                raise ValueError("non-deterministic generation")
            row = [trial, length, *metrics, peak, digest]
            writer.writerow(row)
            file.flush()
            print(*row, flush=True)
            path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "base", "cache", "out"):
        parser.add_argument("--"+key, required=True, type=Path)
    parser.add_argument("--bf16", type=Path, help="BF16 boundary shard directory")
    parser.add_argument("--card", type=int, choices=[1,2], default=1)
    parser.add_argument("--previous", type=Path,
                        help="completed prefix from the same configuration; write new rows separately")
    parser.add_argument("--min-tokens", type=int, default=2048)
    parser.add_argument("--max-tokens", type=int, default=1048576)
    parser.add_argument("mode", choices=["verify","sweep"])
    args = parser.parse_args()
    boundary = str(args.bf16.resolve()) if args.bf16 is not None else None
    if args.previous is not None and boundary_weights(args.previous) != boundary:
        parser.error("--previous used different boundary weights")
    args.out.mkdir()
    (args.out / "boundaries.json").write_text(json.dumps({"bf16": boundary}) + "\n")
    (verify if args.mode == "verify" else sweep)(args)


if __name__ == "__main__":
    main()
