"""Matched R9700 or 8060S Glimmer runs. Execute each shard inside a gpu-run lease."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil

from glimmer_pclq_parity import (gpu_dispatch, ids, proposal_counts, require_backend, run)

CASES = ("EN", "JP", "CODE", "ECHO_EN", "ECHO_JP", "ECHO_CODE")
CONDITIONS = ("II", "IB", "PB", "ZB", "ZI")
SPEC_MODES = ("3", "7", "15", "auto", "gpu")
MODES = ("plain", "native", "aql", *SPEC_MODES, *("native-" + m for m in SPEC_MODES))
CARDS = {"gfx1201": 1, "gfx1151": 2}
ROOT = Path(__file__).resolve().parents[1]
REFERENCES = ROOT / "docs/measurements/glimmer-pclq/bf16-ids"


def prompts(full):
    if hashlib.sha256(full.read_bytes()).hexdigest() != (
            "cbb10a210e649b0b76a5b1708d99893fa7bb94c7b54fad36a7b9475cb53d68ad"):
        raise ValueError("unexpected full.ids")
    corpus = list(map(int, full.read_text().split()))
    result = {key: ids((REFERENCES / f"{key}.plain").read_text(), "prompt") for key in CASES}
    # Preserve the chat prefix and final assistant marker. Replace the
    # user question by an equal number of unrelated raw history tokens.
    for name in CASES[3:]:
        x = result[name]
        user = next(i for i in range(len(x) - 2) if x[i:i+3] == [200022, 1556, 200023])
        start = user + 3
        end = x.index(200008, start)
        result["CONTROL_" + name[5:]] = x[:start] + corpus[4096:4096+end-start] + x[end:]
    result["2K"] = corpus[:2048]
    return result


def options(args, condition):
    cmd = [str(args.bin_dir / "uka-glimmer-run"), "--model", str(args.model)]
    if condition[0] != "I":
        cmd += ["--pclq-cache", str(args.z2 if condition[0] == "Z" else args.p4)]
    if condition[1] == "B":
        cmd += ["--pclq-bf16", str(args.bf16)]
    return cmd


def one(text, pattern):
    found = re.findall(pattern, text, re.M)
    if len(found) != 1:
        raise ValueError(f"expected one {pattern}")
    return found[0]


def dispatch(mode):
    if mode == "native":
        return "native", "plain"
    if mode == "aql":
        return "aql", "gpu"
    if mode.startswith("native-"):
        return "native", mode.removeprefix("native-")
    return "hip", mode


def parse(text, prompt, mode):
    backend, policy = dispatch(mode)
    require_backend(text, backend)
    ib_marks = [s for s in text.splitlines() if s.startswith("[glimmer] fixed IB")]
    if bool(ib_marks) != (backend == "native"):
        raise ValueError("wrong fixed IB backend")
    nodes = []
    for line in ib_marks:
        match = re.fullmatch(r"\[glimmer\] fixed IB nodes=([1-9]\d*)", line)
        if not match or int(match[1]) > 2048:
            raise ValueError("invalid fixed IB evidence")
        nodes.append(int(match[1]))
    if nodes and policy == "plain" and len(nodes) != 1:
        raise ValueError("multiple plain graphs")
    if len(prompt) < 2048:
        if ids(text, "prompt") != prompt:
            raise ValueError("prompt changed")
    elif one(text, r"^prompt: (\d+) tokens$") != "2048":
        raise ValueError("truncated prefill")
    tokens = ids(text, "generated")
    if len(tokens) != 256:
        raise ValueError("wrong output length")
    stats = {"resident": int(one(text, r"^resident model bytes=(\d+)$")),
             "projections": int(one(text, r"^resident projection bytes=(\d+)$"))}
    if policy == "plain":
        n, pre, sec = one(text, r"^pclq prompt=(\d+) prefill_s=([\d.]+) ttft_s=[\d.]+ "
                                r"replays=255 replay_s=([\d.]+)$")
        if int(n) != len(prompt) or float(pre) <= 0 or float(sec) <= 0:
            raise ValueError("missing timing")
        stats.update(prefill=int(n)/float(pre), replay=255/float(sec))
    else:
        stats.update(proposal_counts(text, int(policy) if policy.isdigit() else "auto"))
    stats.update(gpu_dispatch(text, stats.get("rounds", 0), policy == "gpu"))
    if nodes:
        if policy == "gpu" and len(nodes) != sum(v > 0 for v in stats["rounds_by_width"].values()):
            raise ValueError("missing or duplicate device-selected graph")
        stats["ib_nodes"] = nodes
    return tokens, stats


def benchmark(args):
    panel = prompts(args.full)
    # KFD discovery ignores HIP visibility. Pin it before opening any worker.
    os.environ["UKA_GLIMMER_NATIVE_ARCH"] = args.arch
    sensor = Path(f"/sys/class/drm/card{CARDS[args.arch]}/device/mem_info_vram_used")
    for key in ("UKA_NATIVE_PERF", "UKA_GLIMMER_GPU_TRACE", "UKA_NATIVE_HCQ", "UKA_GLIMMER_HCP"):
        os.environ.pop(key, None)
    os.environ.update(UKA_GLIMMER_GRAPH="1", UKA_GLIMMER_REQUIRE_IB="1")
    zp4 = os.environ.get("UKA_GLIMMER_ZP4") == "1"
    if zp4 and args.condition[0] != "Z":
        raise ValueError("ZP4 needs a Z2 source")
    folder = args.out / args.condition / args.case
    folder.mkdir(parents=True, exist_ok=True)
    prompt = panel[args.case]
    path = folder / "input.ids"
    prompt_text = " ".join(map(str, prompt))
    if not path.exists():
        path.write_text(prompt_text)
    if path.read_text() != prompt_text:
        raise ValueError("stale input")
    reference = None
    for index, mode in enumerate(args.modes):
        if shutil.disk_usage(folder).free < 5 << 30:
            raise RuntimeError("disk reserve")
        cmd = options(args, args.condition)
        backend, policy = dispatch(mode)
        if backend != "hip":
            cmd[0] += "-" + backend
        cmd += ["--backend", backend, "--chunk", "256", "--max-seq", "4096",
                "--prompt-file", str(path), "--max-new", "256", "--pclq-fixed"]
        if policy != "plain":
            cmd += ["--drafter", str(args.drafter), "--draft-width",
                    policy if policy.isdigit() else "auto"]
            if policy == "gpu":
                cmd += ["--gpu-spec"]
        log = folder / f"{args.tag}-{index}-{mode}.log"
        text, stats = run(cmd, log, sensor, args.arch)
        tokens, extra = parse(text, prompt, mode)
        evidence = re.findall(r"^ZP4 resident projections 416 bytes=(\d+)$", text, re.M)
        if evidence != ([str(extra["projections"])] if zp4 else []):
            raise ValueError("incorrect ZP4 dispatch")
        stats["zp4"] = zp4
        if reference is None:
            if mode != "plain":
                raise ValueError("first run must be HIP plain")
            reference = tokens
        if tokens != reference:
            raise ValueError(f"{log}: first mismatch {next(i for i in range(256) if tokens[i]!=reference[i])}")
        stats.update(extra, arch=args.arch, case=args.case, condition=args.condition, mode=mode, index=index,
                     token_sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest())
        with log.with_suffix(".json").open("x") as f:
            json.dump(stats, f, allow_nan=False)
        print(log, "256 exact", stats["tok_s"], stats["peak_bytes"], flush=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("bin-dir", "model", "drafter", "p4", "z2", "bf16", "full", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--arch", choices=CARDS, default="gfx1201")
    p.add_argument("condition", choices=CONDITIONS)
    p.add_argument("case")
    p.add_argument("tag")
    p.add_argument("modes", nargs="+", choices=MODES)
    return p


if __name__ == "__main__":
    benchmark(parser().parse_args())
