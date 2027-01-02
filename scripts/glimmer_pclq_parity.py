"""Run under gpu-run on R9700. Compare fixed-length PCLQ greedy generations."""
import argparse
import json
import math
from pathlib import Path
import re
import subprocess
import time

PROMPTS = {
    "EN": "Describe how a compiler turns source code into machine code in detail.",
    "JP": "日本の四季について、それぞれの季節の特徴を詳しく説明してください。",
    "CODE": "Write a Python implementation of a binary search tree with insertion, deletion and tests.",
}


def ids(log, label):
    lines = [line for line in log.splitlines() if line.startswith(label + ":")]
    if len(lines) != 1 or not re.fullmatch(r"(?: [0-9]+)+", lines[0][len(label) + 1:]):
        raise ValueError(f"missing, duplicate or malformed {label} IDs")
    tokens = list(map(int, lines[0].split()[1:]))
    if max(tokens) >= 202048:
        raise ValueError(f"out-of-vocabulary {label} ID")
    return tokens


def compare(plain, spec):
    if ids(plain, "prompt") != ids(spec, "prompt"):
        raise ValueError("prompt mismatch")
    a, b = ids(plain, "generated"), ids(spec, "generated")
    if len(a) != 256 or len(b) != 256:
        raise ValueError(f"short or excess generation: {len(a)}, {len(b)}")
    if a != b:
        raise ValueError(f"first mismatch at {next(i for i in range(256) if a[i] != b[i])}")


def proposal_counts(log, width):
    """Validate a 256-token run with room to verify the entire final block."""
    lines = [line for line in log.splitlines() if line.startswith("speculative width ")]
    if width == "auto":
        header = (r"auto: final (0|3|7|15), switches ([0-9]+), probes ([0-9]+), "
                  r"rounds ([0-9]+) \(w0 ([0-9]+), w3 ([0-9]+), w7 ([0-9]+), w15 ([0-9]+)\)")
    elif width in (1, 3, 7, 15):
        header = rf"{width}: rounds ([0-9]+)"
    else:
        raise ValueError("invalid draft width")
    match = re.fullmatch(
        "speculative width " + header +
        r", drafted ([0-9]+), accepted ([0-9]+) \(([0-9]+\.[0-9])%\), "
        r"target forwards ([0-9]+), ([0-9]+\.[0-9]+) tok/s",
        lines[0]) if len(lines) == 1 else None
    if not match:
        raise ValueError("missing, duplicate or malformed speculative summary")
    *counts, drafted, accepted, percentage, forwards, rate = match.groups()
    drafted, accepted = int(drafted), int(accepted)
    extra = {}
    if width == "auto":
        final, switches, probes, rounds, w0, w3, w7, w15 = map(int, counts)
        if (rounds != w0 + w3 + w7 + w15 or switches > rounds or probes > rounds - w0):
            raise ValueError("inconsistent adaptive round counts")
        expected = 3 * w3 + 7 * w7 + 15 * w15
        max_width = 15 if w15 else 7 if w7 else 3
        extra = {"final_width": final, "switches": switches, "probes": probes,
                 "rounds_by_width": {"0": w0, "3": w3, "7": w7, "15": w15}}
    else:
        rounds = int(counts[0])
        expected, max_width = rounds * width, width
    # The printed percentage is rounded to the nearest tenth of a percent.
    tenths = int(percentage.replace(".", ""))
    if (not 0 < rounds <= 256 or drafted <= 0 or drafted != expected or accepted > drafted
            or not 256 <= rounds + accepted <= 256 + max_width or int(forwards) <= rounds
            or not 0 < float(rate) < math.inf
            or 2 * abs(1000 * accepted - tenths * drafted) > drafted):
        raise ValueError("inconsistent proposal counts")
    return {"rounds": rounds, "drafted": drafted, "accepted": accepted, **extra}


def decode_rate(log, speculative):
    """Require one well-formed measurement for the requested decoding mode."""
    lines = [line for line in log.splitlines()
             if line.startswith(("gpu prefill", "pclq speculative decode"))]
    prefix = (r"pclq speculative " if speculative else
              r"gpu prefill [0-9]+\.[0-9]+ s \([0-9]+\.[0-9]+ tok/s\), ")
    if len(lines) != 1:
        raise ValueError("missing or duplicate decode rate")
    match = re.fullmatch(prefix + r"decode ([0-9]+\.[0-9]+) tok/s", lines[0])
    if not match or not 0 < float(match[1]) < math.inf:
        raise ValueError("invalid decode rate")
    return float(match[1])


def require_backend(text, backend):
    if backend is None:
        return
    values = [line for line in text.splitlines() if line.startswith("glimmer backend:")]
    if values != ["glimmer backend: " + backend]:
        raise ValueError(f"missing, duplicate or wrong backend (expected {backend})")


def gpu_dispatch(text, rounds, enabled):
    """Check route transfers and, for ROCr, the device queue for a 256-ID run."""
    marks = [s for s in text.splitlines() if s.startswith("gpu-spec")]
    batches = [s for s in text.splitlines() if s.startswith("[aql] GPU")]
    if not enabled:
        if marks or batches:
            raise ValueError("unexpected GPU speculation")
        return {}
    if not 1 <= rounds <= 256:
        raise ValueError("unexpected GPU round count")
    match = re.fullmatch(r"gpu-spec rounds (\d+) handoffs (\d+) route-bytes (\d+)",
                         marks[0]) if len(marks) == 1 else None
    if not match:
        raise ValueError("missing, duplicate or malformed GPU speculation summary")
    actual, handoffs, size = map(int, match.groups())
    names = [s.split()[-1] for s in text.splitlines() if s.startswith("glimmer backend:")]
    if names not in (["hip"], ["native"], ["aql"]):
        raise ValueError("invalid GPU speculation backend")
    require_backend(text, names[0])
    aql = names[0] == "aql"
    if actual != rounds or handoffs != (1 if aql else rounds) or size != 8 * handoffs:
        raise ValueError("inconsistent GPU handoff count")
    result = {"handoffs": handoffs, "route_bytes": size}
    if aql:
        batch = re.fullmatch(rf"\[aql\] GPU rounds={rounds} packets=(\d+)",
                             batches[0]) if len(batches) == 1 else None
        if not batch or not 2 * rounds + 1 <= int(batch[1]) <= 2048 * rounds + 1:
            raise ValueError("invalid AQL device queue summary")
        result["packets"] = int(batch[1])
    elif batches:
        raise ValueError("unexpected AQL device queue")
    return result


def run(cmd, path, sensor, arch="gfx1201"):
    peak = 0
    with path.open("x") as log, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT) as proc:
        try:
            deadline = time.monotonic() + 240
            while proc.poll() is None:
                peak = max(peak, int(sensor.read_text()))
                if peak >= 31 << 30 or time.monotonic() > deadline:
                    raise RuntimeError(f"VRAM or time limit: {peak} bytes")
                time.sleep(0.01)
        finally:
            if proc.poll() is None:
                proc.kill()
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, cmd)
    text = path.read_text()
    if not peak or arch not in text:
        raise ValueError(f"missing VRAM measurement or wrong device in {path}")
    return text, {"tok_s": decode_rate(text, "--drafter" in cmd), "peak_bytes": peak}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("binary", "model", "cache", "bf16", "drafter", "out"):
        parser.add_argument("--" + flag, required=True)
    parser.add_argument("--card", type=int, default=1)
    parser.add_argument("--backend", choices=("hip", "native", "aql"),
                        help="select a Glimmer executor via uka and require matching evidence")
    parser.add_argument("--draft-width", choices=("1", "3", "7", "15", "auto"),
                        help="default 3, or auto with --gpu-spec")
    parser.add_argument("--gpu-spec", action="store_true",
                        help="require GPU-controlled verification and validate route transfers")
    parser.add_argument("--reference", type=Path,
                        help="also require exact agreement with a previous run's plain logs")
    parser.add_argument("--replay-prompts", action="store_true",
                        help="use the reference's rendered IDs, including the original chat date")
    args = parser.parse_args()
    if args.replay_prompts and args.reference is None:
        parser.error("--replay-prompts needs --reference")
    if args.draft_width is None:
        args.draft_width = "auto" if args.gpu_spec else "3"
    if args.gpu_spec and args.draft_width == "1":
        parser.error("--gpu-spec needs width 3, 7, 15 or auto")
    width = "auto" if args.draft_width == "auto" else int(args.draft_width)
    sensor = Path(f"/sys/class/drm/card{args.card}/device/mem_info_vram_used")
    directory = Path(args.out)
    directory.mkdir()
    for key, prompt in PROMPTS.items():
        cmd = [args.binary, "--model", args.model, "--pclq-cache", args.cache,
               "--pclq-bf16", args.bf16, "--max-seq", "2048", "--max-new", "256",
               "--pclq-fixed"]
        if args.backend:
            cmd += ["--backend", args.backend]
        reference = None
        if args.reference is not None:
            reference = (args.reference / f"{key}.plain").read_text()
            compare(reference, reference)
        if args.replay_prompts:
            path = directory / f"{key}.ids"
            path.write_text(" ".join(map(str, ids(reference, "prompt"))))
            cmd += ["--prompt-file", str(path)]
        else:
            cmd += ["--chat", "--prompt-text", prompt]
        results = {}
        plain, results["plain"] = run(cmd, directory / f"{key}.plain", sensor)
        require_backend(plain, args.backend)
        gpu_dispatch(plain, 0, False)
        if reference is not None:
            compare(reference, plain)
        draft = ["--drafter", args.drafter, "--draft-width", str(args.draft_width)]
        if args.gpu_spec:
            draft.append("--gpu-spec")
        spec, results["spec"] = run(cmd + draft, directory / f"{key}.spec", sensor)
        require_backend(spec, args.backend)
        results["spec"].update(proposal_counts(spec, width))
        results["spec"].update(gpu_dispatch(spec, results["spec"]["rounds"], args.gpu_spec))
        compare(plain, spec)
        print(key, json.dumps(results), "256/256", flush=True)


if __name__ == "__main__":
    main()
