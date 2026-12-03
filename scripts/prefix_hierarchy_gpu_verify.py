"""Run the prefix hierarchy parity and TTFT experiment inside one GPU job."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import urllib.request

from hybrid_prefix_checkpoint_gpu import post_json, request_payload, stop_proc, wait_port


def server_command(args, port, disk_dir):
    command = [
        "env", "UKA_BANDIT_SPEC=0", "UKA_CKPT_MAX_MB=0",
        f"UKA_PREFIX_DISK_DIR={disk_dir}", "UKA_PREFIX_DISK_MAX_GB=16",
        args.bin, "--model", args.model, "--max-seq", "131072",
        "--hot-experts", str(args.hot_experts), "--hot-uniform", "--no-save-profile",
        "--kv-int8", "--serve", f"127.0.0.1:{port}",
    ]
    if args.exl3:
        command += ["--exl3", args.exl3]
    if args.dflash2:
        command += ["--dflash2", args.dflash2, "--dflash2-drafts", "7", "--tree-spec", "8"]
    return command


@contextmanager
def server(command, port, log_path):
    env = {key: value for key, value in os.environ.items() if not key.startswith("UKA_")}
    with log_path.open("w") as log:
        proc = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            wait_port(port, proc, log_path, timeout=3600)
            yield
        finally:
            stop_proc(proc)


def first_content_ms(port, payload):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps({**payload, "stream": True}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start = time.monotonic()
    first = None
    timings = None
    with urllib.request.urlopen(req, timeout=3600) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            chunk = json.loads(line.removeprefix(b"data: "))
            if first is None and chunk["choices"][0]["delta"].get("content"):
                first = (time.monotonic() - start) * 1000
            if "timings" in chunk:
                timings = chunk["timings"]
    return first, timings


def verify(args, size, root, port):
    disk = root / "checkpoints"
    cold_log = root / "cold.log"
    warm_log = root / "restart.log"
    payload = request_payload(
        [{"role": "user", "content": " alpha" * size + "\nWrite a sentence about memory."}],
        max_tokens=32, seed=1234,
    )
    command = server_command(args, port, disk)
    with server(command, port, cold_log):
        cold = post_json(port, {**payload, "checkpoint_key": f"verify-{size}"})
    if not any(disk.glob("*.uckp")):
        raise RuntimeError("seed server produced no disk checkpoint")
    with server(command, port, warm_log):
        warm = post_json(port, payload)
        ttft, streamed = first_content_ms(port, payload)

    actual = cold["usage"]["prompt_tokens"]
    if abs(actual - size) > size // 100:
        raise RuntimeError(f"expected approximately {size} tokens, got {actual}")
    if (cold["timings"]["cache_hit_tokens"] != 0 or
            warm["timings"]["cache_hit_tokens"] != actual or
            not streamed or streamed["cache_hit_tokens"] != actual or
            "Restored disk checkpoint" not in warm_log.read_text(errors="replace")):
        raise RuntimeError(f"{size}: expected cold miss and full NVMe hits after restart")
    if not cold["token_ids"] or cold["token_ids"] != warm["token_ids"]:
        raise RuntimeError(f"{size}: target token ID parity failed")
    for key in ("spec_steps", "spec_drafts", "spec_accepted"):
        if cold["timings"][key] != warm["timings"][key]:
            raise RuntimeError(f"{size}: {key} parity failed")
    if ttft is None:
        raise RuntimeError(f"{size}: the warm stream did not emit content")
    return {
        "prompt_tokens": actual,
        "cache_hit_tokens": warm["timings"]["cache_hit_tokens"],
        "cold_prefill_ms": cold["timings"]["prefill_ms"],
        "restart_prefill_ms": warm["timings"]["prefill_ms"],
        "warm_ttft_ms": ttft,
        "generated_token_ids": warm["token_ids"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--exl3")
    parser.add_argument("--dflash2")
    parser.add_argument("--hot-experts", type=int)
    parser.add_argument("--port", type=int, default=18620)
    parser.add_argument("--out", type=Path, required=True, help="new, job-visible output directory")
    args = parser.parse_args()
    if args.hot_experts is None:
        args.hot_experts = 360 if args.exl3 else 165
    sizes = (16384, 65536)
    if os.environ.get("DRY_RUN") == "1":
        invocation = ["gpu-run", "r9700", "--timeout", "14400", "--idle-max", "3600", "--detach",
                      "--", "python3", "-B", __file__]
        print("DRY_RUN: lease r9700, start verifier, wait for job, release lease.")
        print(shlex.join(invocation + sys.argv[1:]))
        for offset, size in enumerate(sizes):
            disk = args.out / str(size) / "checkpoints"
            print(shlex.join(server_command(args, args.port + offset, disk)))
            print(f"  {size}: cold explicit snapshot, restart, exact-hit token parity, warm SSE TTFT")
        return

    args.out.mkdir(parents=True, exist_ok=False)
    results = []
    for offset, size in enumerate(sizes):
        root = args.out / str(size)
        root.mkdir()
        results.append(verify(args, size, root, args.port + offset))
        print(json.dumps(results[-1]), flush=True)
    (args.out / "report.json").write_text(json.dumps({"results": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
