#!/usr/bin/env python3
"""Cold-vs-restored validation for HYBRID_PREFIX_CHECKPOINT.

Runs two sequential persistent-server sessions per prompt size through gpu-run:
  cold: UKA_PREFIX_CHECKPOINT absent
  warm: UKA_PREFIX_CHECKPOINT=1 (post-prefill and post-generation checkpoints)

The second turn of a deterministic two-turn conversation must match exactly:
generated text, generated token IDs, and DFlash2 acceptance counters. The
server's measured prefill_ms is the TTFT metric; warm cache_hit_tokens and the
cold/warm TTFT ratio are written to report.json/report.md.

No GPU is touched with --dry-run (or DRY_RUN=1): the script only prints the
gpu-run commands and request plan.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

WORDS = (
    "alpha beta gamma delta epsilon zeta eta theta "
    "kernel memory checkpoint radix recurrent position attention convolution "
    "oracle evidence tool agent transcript invariant restoration prefix "
).split()


def words(n: int, tag: int) -> str:
    out = []
    for i in range(n):
        out.append(WORDS[(i + tag * 17) % len(WORDS)])
        if i % 89 == 88:
            out.append(f"section{i // 89}")
    return " ".join(out)


def post_json(port: int, payload: dict, timeout: float = 7200.0) -> dict:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def wait_port(port: int, proc: subprocess.Popen, log_path: Path, timeout: float = 1200.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(errors="replace")[-4000:] if log_path.exists() else ""
            raise RuntimeError(f"server exited rc={proc.returncode}\n{tail}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1.0):
                return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError(f"server on port {port} did not become ready")


def stop_proc(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=15)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            pass
        proc.wait(timeout=15)


def server_cmd(args: argparse.Namespace, port: int) -> list[str]:
    cmd = []
    if args.gpu_run != "none":
        cmd += ["gpu-run", args.gpu_run, "--timeout", str(args.gpu_timeout), "--"]
    cmd += [
        args.bin,
        "--model", args.model,
        "--exl3", args.exl3,
        "--dflash2", args.dflash2,
        "--dflash2-drafts", str(args.drafts),
        "--tree-spec", str(args.tree_nodes),
        "--hot-experts", str(args.hot_experts),
        "--kv-int8",
        "--max-seq", str(args.max_seq),
        "--no-save-profile",
        "--serve", f"127.0.0.1:{port}",
    ]
    return cmd


def request_payload(messages: list[dict], max_tokens: int, seed: int) -> dict:
    return {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": seed,
        "stream": False,
        "return_token_ids": True,
    }


def run_session(args: argparse.Namespace, size: int, mode: str, port: int, out: Path) -> dict:
    log_path = out / f"{size}_{mode}_server.log"
    cmd = server_cmd(args, port)
    env = dict(os.environ)
    # Controlled experiment: inherited UKA_* tuning/adaptive controllers must
    # not leak into one session. BanditSpec is timing-dependent by design, so
    # pin the fixed deterministic draft policy for acceptance-counter parity;
    # explicit --env KEY=VAL below remains available for intentional overrides.
    for k in list(env):
        if k.startswith("UKA_"):
            del env[k]
    env["UKA_BANDIT_SPEC"] = "0"
    if mode == "warm":
        env["UKA_PREFIX_CHECKPOINT"] = "1"
        env["UKA_CKPT_MAX_MB"] = str(args.ckpt_max_mb)
        env["UKA_CKPT_MAX_SLOTS"] = str(args.ckpt_slots)
    else:
        env.pop("UKA_PREFIX_CHECKPOINT", None)
    for kv in args.env:
        k, v = kv.split("=", 1)
        env[k] = v

    with log_path.open("w") as log:
        proc = subprocess.Popen(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
    try:
        wait_port(port, proc, log_path, args.start_timeout)
        base_context = words(size, 11)
        system = {"role": "system", "content": "You are a exacting agent. Preserve facts and answer deterministically."}
        user1 = {
            "role": "user",
            "content": base_context + "\n\nTask: identify the invariant and summarize it in exact terms.",
        }
        r1 = post_json(port, request_payload([system, user1], args.turn1_tokens, args.seed), args.request_timeout)
        a1 = r1["choices"][0]["message"]["content"]

        # Poison the live KV prefix in both sessions. Without this the "cold"
        # second turn would incorrectly reuse the server's still-live prefix;
        # with it, cold performs essentially a full prefill while warm must
        # discover and restore the immutable post-turn-1 checkpoint.
        poison = {"role": "user", "content": "zzq unrelated poison branch. Answer with one word."}
        post_json(port, request_payload([poison], 1, args.seed + 1), args.request_timeout)

        user2 = {
            "role": "user",
            "content": "Continue the previous analysis. Name the copy-on-write ownership rule and do not repeat the first answer.",
        }
        messages2 = [system, user1, {"role": "assistant", "content": a1}, user2]
        r2 = post_json(port, request_payload(messages2, args.turn2_tokens, args.seed), args.request_timeout)
        return {"turn1": r1, "turn2": r2, "assistant1": a1, "mode": mode}
    finally:
        stop_proc(proc)


def dry_run(args: argparse.Namespace, out: Path) -> None:
    print("DRY-RUN hybrid prefix checkpoint validation")
    print(f"output: {out}")
    for isize, size in enumerate(args.sizes):
        for mode in ("cold", "warm"):
            port = args.port + isize * 20 + (0 if mode == "cold" else 1)
            cmd = server_cmd(args, port)
            envline = "UKA_PREFIX_CHECKPOINT=1 " if mode == "warm" else ""
            print(f"\n[{size} {mode}] {envline}" + " ".join(cmd))
        print(f"  requests: turn1 + live-prefix poison + turn2, target context words={size}, "
          f"turn1_tokens={args.turn1_tokens}, turn2_tokens={args.turn2_tokens}")
        print("  gates: turn1/turn2 text equal, token_ids equal, spec counters equal; report TTFT ratio")


def one_turn_view(resp: dict) -> dict:
    return {
        "text": resp["choices"][0]["message"]["content"],
        "ids": resp.get("token_ids", []),
        "timings": resp.get("timings", {}),
        "usage": resp.get("usage", {}),
    }


def compare_or_raise(size: int, cold: dict, warm: dict) -> dict:
    result = {"size": size, "turns": {}, "pass": True}
    errors = []
    for turn in ("turn1", "turn2"):
        c = one_turn_view(cold[turn])
        w = one_turn_view(warm[turn])
        row = {
            "cold_prefill_ms": c["timings"].get("prefill_ms"),
            "warm_prefill_ms": w["timings"].get("prefill_ms"),
            "warm_cache_hit_tokens": w["timings"].get("cache_hit_tokens"),
            "cold_prompt_tokens": c["usage"].get("prompt_tokens"),
            "warm_prompt_tokens": w["usage"].get("prompt_tokens"),
            "text_equal": c["text"] == w["text"],
            "token_ids_equal": c["ids"] == w["ids"],
            "spec_counters_equal": all(
                c["timings"].get(k) == w["timings"].get(k)
                for k in ("spec_steps", "spec_drafts", "spec_accepted")
            ),
        }
        if row["cold_prefill_ms"] and row["warm_prefill_ms"]:
            row["ttft_speedup"] = row["cold_prefill_ms"] / max(1e-9, row["warm_prefill_ms"])
        for k in ("text_equal", "token_ids_equal", "spec_counters_equal"):
            if not row[k]:
                errors.append(f"{size}/{turn}: {k} failed")
                result["pass"] = False
        result["turns"][turn] = row
    if errors:
        result["errors"] = errors
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True, help="uka binary")
    ap.add_argument("--model", required=True, help="GGUF model directory")
    ap.add_argument("--exl3", required=True, help="EXL3 checkpoint directory")
    ap.add_argument("--dflash2", required=True, help="DFlash2 checkpoint directory")
    ap.add_argument("--sizes", type=int, nargs="+", default=[16384, 65536])
    ap.add_argument("--max-seq", type=int, default=131072)
    ap.add_argument("--turn1-tokens", type=int, default=32)
    ap.add_argument("--turn2-tokens", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--drafts", type=int, default=7)
    ap.add_argument("--tree-nodes", type=int, default=8)
    ap.add_argument("--hot-experts", type=int, default=360,
                    help="per-layer hot-expert slots; 360 leaves R9700 room for DFlash2 and 128K KV")
    ap.add_argument("--gpu-run", choices=["none", "r9700", "all"], default="all")
    ap.add_argument("--gpu-timeout", type=int, default=14400)
    ap.add_argument("--port", type=int, default=18600)
    ap.add_argument("--ckpt-max-mb", type=int, default=8192)
    ap.add_argument("--ckpt-slots", type=int, default=8)
    ap.add_argument("--start-timeout", type=float, default=1800.0)
    ap.add_argument("--request-timeout", type=float, default=7200.0)
    ap.add_argument("--env", action="append", default=[], help="extra KEY=VAL forced into both server sessions")
    ap.add_argument("--out", default="bench_out/hybrid_prefix_checkpoint")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.dry_run or os.environ.get("DRY_RUN") == "1":
        dry_run(args, out)
        return 0

    all_rows = []
    for isize, size in enumerate(args.sizes):
        base_port = args.port + isize * 20
        cold = run_session(args, size, "cold", base_port, out)
        warm = run_session(args, size, "warm", base_port + 1, out)
        row = compare_or_raise(size, cold, warm)
        all_rows.append(row)
        with (out / f"{size}_cold.json").open("w") as f:
            json.dump(cold, f, indent=2, ensure_ascii=False)
        with (out / f"{size}_warm.json").open("w") as f:
            json.dump(warm, f, indent=2, ensure_ascii=False)

    passed = all(r["pass"] for r in all_rows)
    report = {"overall": "PASS" if passed else "FAIL", "results": all_rows}
    with (out / "report.json").open("w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    lines = ["# HYBRID_PREFIX_CHECKPOINT cold vs restored", "", f"overall: **{report['overall']}**", ""]
    for row in all_rows:
        t2 = row["turns"]["turn2"]
        lines.append(
            f"- {row['size']}: turn2 TTFT {t2.get('cold_prefill_ms')} ms cold / "
            f"{t2.get('warm_prefill_ms')} ms warm, speedup {t2.get('ttft_speedup', 0):.2f}x, "
            f"cache_hit={t2.get('warm_cache_hit_tokens')}, pass={row['pass']}"
        )
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
