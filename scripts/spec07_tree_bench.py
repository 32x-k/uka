#!/usr/bin/env python3
"""SPEC-07 fixed-tree/EVICT measurement driver.

Runs independent CLI generations with explicit, stripped UKA_* environments,
records raw stdout/stderr/token IDs incrementally, and summarizes strict
lossless parity plus pooled speed/acceptance metrics.  The script never writes
baselines and has no machine-local model path default.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path

PROMPTS = {
    "p1_code_explain": "Explain in detail how a copy-on-write B-tree works, including node splits, path copying, crash recovery, and a concise example.",
    "p2_code_refactor": "Refactor this Python function for clarity and explain every change: def score(xs): r=[]; for x in xs: if x%2==0: r.append(x*x); else: r.append(x); return sum(r)/len(r) if len(r)>0 else 0",
    "p3_code_bugfind": "Find and explain the concurrency bugs in this design: a worker thread appends results to a shared vector while a reader thread scans it once per second; then propose a corrected implementation in detail.",
    "p4_code_extend": "Extend a small command-line todo application design with recurring tasks, undo, and JSON persistence. Provide data structures, edge cases, and example code.",
    "p5_ja_chat": "週末に一日だけ使えるとき、家計簿アプリを改善するとしたら、優先順位、実装手順、確認方法を詳しく教えてください。",
    "p6_ja_chat": "最近、分散メモを取る習慣を始めたいです。続けやすい書式、振り返り方、失敗しやすい点と対策を具体的に教えてください。",
    "p7_en_reason": "A warehouse has three conveyor lines with different capacities and failure rates. Explain how to compare two scheduling policies using a small discrete-event simulation, including metrics and pitfalls.",
    "p8_en_reason": "A database migration must preserve zero-downtime reads and writes. Reason through a dual-write and backfill plan, compare it with change-data-capture, and give a rollback strategy.",
}
DOMAINS = {
    "code": ("p1_code_explain", "p2_code_refactor", "p3_code_bugfind", "p4_code_extend"),
    "ja": ("p5_ja_chat", "p6_ja_chat"),
    "en": ("p7_en_reason", "p8_en_reason"),
}
STATS_MARKER = "\n\n=== Uka Stats ===\n"
DECODE_RE = re.compile(r"Decode\s*:\s*(\d+)\s*tok in\s*([\d.eE+-]+)\s*s\s*\(([\d.eE+-]+)\s*tok/s\)")
SPEC_RE = re.compile(r"^DForkTree\s*:\s*(\d+)\s*steps,\s*accepted\s*(\d+)/(\d+)\s*drafts\s*\(([\d.eE+-]+)%\),\s*avg\s*([\d.eE+-]+)\s*tok/step", re.M)
EVICT_RE = re.compile(r"^EVICT rounds: (.+)$", re.M)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mode_tree_nodes(mode: str) -> int:
    if mode.startswith("fixed"):
        try:
            n = int(mode[5:])
        except ValueError as exc:
            raise ValueError(f"bad mode {mode!r}") from exc
        if not 2 <= n <= 8:
            raise ValueError(f"fixed mode outside N=2..8: {mode!r}")
        return n
    if mode in ("evict", "evict_tuned"):
        return 8
    if mode == "linear":
        return 0
    raise ValueError(f"unknown mode {mode!r}")


def mode_env(mode: str, diag: bool, extra_env: dict[str, str], tuned_env: dict[str, str] | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("UKA_")}
    env.update({
        "HSA_USERPTR_FOR_PAGED_MEM": "0",
        "UKA_DIRECT_LOAD": "1",
        "UKA_GDN_DECODE_FUSE": "1",
        "UKA_GDN_DECODE_FUSE_IO": "1",
        "UKA_BANDIT_SPEC": "0",
    })
    if mode.startswith("fixed"):
        env["UKA_TREE_EVICT"] = "0"
        env["UKA_TREE_PRECAPTURE"] = "1"
    elif mode in ("evict", "evict_tuned"):
        env["UKA_TREE_EVICT"] = "1"
    if diag:
        env["UKA_TREE_DIAG"] = "1"
    for source in (extra_env, tuned_env if mode == "evict_tuned" else None):
        if not source:
            continue
        for key, value in source.items():
            if key == "UKA_PROF":
                raise ValueError("UKA_PROF may not be injected into benchmark runs")
            if key.startswith("UKA_"):
                env[key] = value
    env.pop("UKA_PROF", None)
    return env


def parse_extra_env(items: list[str]) -> dict[str, str]:
    out = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"--mode-env expects UKA_NAME=value, got {item!r}")
        key, value = item.split("=", 1)
        if not key.startswith("UKA_"):
            raise ValueError(f"--mode-env key must start UKA_: {item!r}")
        out[key] = value
    return out


def read_ids(path: Path) -> list[int]:
    try:
        return [int(line) for line in path.read_text(encoding="ascii").splitlines() if line.strip()]
    except Exception:
        return []


def parse_run(stdout_path: Path, stderr_path: Path, ids_path: Path) -> dict:
    stdout = stdout_path.read_text(encoding="utf-8", errors="replace")
    stats = stdout.split(STATS_MARKER, 1)[1] if STATS_MARKER in stdout else ""
    out = {"stats_found": bool(stats)}
    m = DECODE_RE.search(stats)
    if m:
        out.update(decode_tok=int(m.group(1)), decode_s=float(m.group(2)), decode_tps=float(m.group(3)))
    m = SPEC_RE.search(stats)
    if m:
        out.update(steps=int(m.group(1)), accepted=int(m.group(2)), drafts=int(m.group(3)),
                   accept_pct=float(m.group(4)), avg_tok_step=float(m.group(5)))
    else:
        out.update(steps=0, accepted=0, drafts=0, accept_pct=None, avg_tok_step=None)
    evict_rounds = {}
    m = EVICT_RE.search(stats)
    if m:
        for n, count in re.findall(r"N=(\d+) (\d+)", m.group(1)):
            evict_rounds[int(n)] = int(count)
    out["evict_rounds"] = evict_rounds
    ids = read_ids(ids_path)
    out["id_count"] = len(ids)
    out["ids_sha256"] = hashlib.sha256(("\n".join(map(str, ids)) + "\n").encode()).hexdigest() if ids else None
    diag_rows = []
    diag_path = stderr_path.with_suffix(".diag.jsonl")
    with stderr_path.open("r", encoding="utf-8", errors="replace") as f, diag_path.open("w", encoding="utf-8") as df:
        for line in f:
            if line.startswith("TREE_DIAG "):
                payload = line[len("TREE_DIAG "):].strip()
                df.write(payload + "\n")
                try:
                    diag_rows.append(json.loads(payload))
                except json.JSONDecodeError:
                    pass
    if diag_rows:
        step_ms = [float(r["step_ms"]) for r in diag_rows if "step_ms" in r]
        out.update(diag_count=len(diag_rows), diag_path=str(diag_path),
                   diag_step_ms_mean=statistics.fmean(step_ms) if step_ms else None,
                   diag_step_ms_median=statistics.median(step_ms) if step_ms else None)
    else:
        out.update(diag_count=0, diag_path=None)
    return out


def summarize(out_dir: Path, expected_tokens: int) -> tuple[dict, int]:
    runs = []
    runs_path = out_dir / "runs.jsonl"
    if runs_path.exists():
        for line in runs_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                runs.append(json.loads(line))
    summary = {"runs": len(runs), "valid": 0, "invalid": [], "parity": {}, "modes": {}, "domains": {}}
    by_prompt_mode: dict[tuple[str, str], list[dict]] = {}
    for r in runs:
        by_prompt_mode.setdefault((r["prompt"], r["mode"]), []).append(r)
        ok = (r["rc"] == 0 and not r.get("timed_out") and r.get("stats_found") and
              r.get("decode_tok") == expected_tokens and r.get("id_count") == expected_tokens)
        r["valid"] = bool(ok)
        if ok:
            summary["valid"] += 1
        else:
            summary["invalid"].append({"mode": r["mode"], "prompt": r["prompt"], "rep": r["rep"],
                                       "rc": r["rc"], "decode_tok": r.get("decode_tok"),
                                       "id_count": r.get("id_count"), "stats_found": r.get("stats_found")})
    refs: dict[str, dict] = {}
    for r in runs:
        if r["mode"] == "linear" and r.get("valid") and r["prompt"] not in refs:
            refs[r["prompt"]] = r
    parity_fail = 0
    parity_total = 0
    for r in runs:
        if r["mode"] == "linear" or not r.get("valid") or r["prompt"] not in refs:
            continue
        parity_total += 1
        same = r.get("ids_sha256") == refs[r["prompt"]].get("ids_sha256")
        r["lossless_parity"] = same
        if not same:
            parity_fail += 1
    if parity_total:
        parity_status = "PASS" if not parity_fail else "FAIL"
    elif refs:
        parity_status = "FAIL"
    else:
        parity_status = "not-run"
    summary["parity"] = {"reference": "linear token IDs", "checked_runs": parity_total,
                         "failures": parity_fail, "status": parity_status}

    def aggregate(rows: list[dict]) -> dict:
        valid = [r for r in rows if r.get("valid")]
        tok = sum(int(r.get("decode_tok") or 0) for r in valid)
        sec = sum(float(r.get("decode_s") or 0.0) for r in valid)
        steps = sum(int(r.get("steps") or 0) for r in valid)
        acc = sum(int(r.get("accepted") or 0) for r in valid)
        drafts = sum(int(r.get("drafts") or 0) for r in valid)
        rounds: dict[str, int] = {}
        for r in valid:
            for n, count in (r.get("evict_rounds") or {}).items():
                rounds[str(n)] = rounds.get(str(n), 0) + int(count)
        selected_rounds = sum(rounds.values())
        mean_n = sum(int(n) * c for n, c in rounds.items()) / selected_rounds if selected_rounds else None
        diag_means = [float(r["diag_step_ms_mean"]) for r in valid if r.get("diag_step_ms_mean") is not None]
        return {
            "runs": len(valid), "tokens": tok, "decode_s": sec,
            "tok_s": tok / sec if sec > 0 else None,
            "steps": steps, "accepted": acc, "drafts": drafts,
            "al": (acc + steps) / steps if steps else None,
            "ms_step": 1000.0 * sec / steps if steps else None,
            "evict_rounds": rounds, "mean_selected_n": mean_n,
            "diag_step_ms_mean": statistics.fmean(diag_means) if diag_means else None,
        }

    modes = sorted({r["mode"] for r in runs})
    prompts = sorted({r["prompt"] for r in runs})
    for mode in modes:
        rows = [r for r in runs if r["mode"] == mode]
        entry = {"overall": aggregate(rows), "prompts": {}}
        for prompt in prompts:
            prs = [r for r in rows if r["prompt"] == prompt]
            if prs:
                entry["prompts"][prompt] = aggregate(prs)
        summary["modes"][mode] = entry
    for domain, dprompts in DOMAINS.items():
        summary["domains"][domain] = {
            mode: aggregate([r for r in runs if r["mode"] == mode and r["prompt"] in dprompts])
            for mode in modes
        }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    failed = bool(summary["invalid"]) or summary["parity"]["status"] == "FAIL"
    return summary, 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--exl3", required=True)
    ap.add_argument("--dflash2", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--modes", nargs="+", required=True)
    ap.add_argument("--prompts", nargs="+", default=list(PROMPTS), choices=list(PROMPTS))
    ap.add_argument("--order", choices=("mode", "abba"), default="mode")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--parity-reference", action="store_true",
                    help="run one linear reference per prompt before the selected modes")
    ap.add_argument("--n-tokens", type=int, default=256)
    ap.add_argument("--max-seq", type=int, default=4096)
    ap.add_argument("--hot-experts", type=int, default=180)
    ap.add_argument("--dflash2-drafts", type=int, default=7)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--diag", action="store_true")
    ap.add_argument("--mode-env", action="append", default=[],
                    help="additional UKA_*=value applied to every non-linear mode")
    ap.add_argument("--tuned-env", action="append", default=[],
                    help="additional UKA_*=value applied only to evict_tuned")
    ap.add_argument("--run-timeout", type=int, default=1800)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    for mode in args.modes:
        mode_tree_nodes(mode)
    if args.order == "abba":
        if len(args.modes) != 2:
            ap.error("--order abba requires exactly two modes")
        if args.reps % 2:
            ap.error("--order abba requires an even --reps count")
    extra_env = parse_extra_env(args.mode_env)
    tuned_env = parse_extra_env(args.tuned_env)
    out_dir = args.out
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "runs.jsonl"
    jsonl = jsonl_path.open("a", encoding="utf-8")

    def one_run(mode: str, prompt: str, rep: int) -> dict:
        stem = f"{mode}__{prompt}__rep{rep}"
        stdout_path = runs_dir / f"{stem}.stdout.txt"
        stderr_path = runs_dir / f"{stem}.stderr.txt"
        ids_path = runs_dir / f"{stem}.ids"
        cmd = [args.bin, "--model", args.model, "--exl3", args.exl3,
               "--kv-int8", "--hot-uniform", "--hot-experts", str(args.hot_experts),
               "--no-save-profile", "--max-seq", str(args.max_seq),
               "--temp", "0", "--seed", str(args.seed),
               "--max-tokens", str(args.n_tokens), "--prompt", PROMPTS[prompt],
               "--token-ids-out", str(ids_path)]
        nodes = mode_tree_nodes(mode)
        if nodes:
            cmd += ["--dflash2", args.dflash2, "--dflash2-drafts", str(args.dflash2_drafts),
                    "--tree-spec", str(nodes)]
        env = mode_env(mode, args.diag and mode != "linear", extra_env if mode != "linear" else {}, tuned_env)
        rec = {"mode": mode, "prompt": prompt, "rep": rep, "cmd": cmd,
               "env_delta": {k: v for k, v in env.items() if k.startswith("UKA_")},
               "stdout_path": str(stdout_path), "stderr_path": str(stderr_path), "ids_path": str(ids_path)}
        if args.dry_run:
            print(" ".join(shlex.quote(x) for x in cmd))
            return rec
        t0 = time.monotonic()
        timed_out = False
        with stdout_path.open("wb") as so, stderr_path.open("wb") as se:
            try:
                proc = subprocess.run(cmd, env=env, stdout=so, stderr=se, timeout=args.run_timeout)
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                rc = -1
                timed_out = True
        rec.update(rc=rc, timed_out=timed_out, wall_s=round(time.monotonic() - t0, 3),
                   text_sha256=sha256_file(stdout_path))
        rec.update(parse_run(stdout_path, stderr_path, ids_path))
        jsonl.write(json.dumps(rec, ensure_ascii=False) + "\n")
        jsonl.flush()
        print(f"[run] {mode} {prompt} rep{rep}: rc={rc} tok={rec.get('decode_tok')} "
              f"tps={rec.get('decode_tps')} steps={rec.get('steps')} wall={rec['wall_s']:.1f}s", flush=True)
        return rec

    if args.dry_run:
        print(f"# modes={args.modes} prompts={args.prompts} order={args.order} reps={args.reps}")
        for mode in args.modes:
            one_run(mode, args.prompts[0], 0)
        return 0

    if args.parity_reference:
        for prompt in args.prompts:
            one_run("linear", prompt, 0)

    if args.order == "mode":
        for mode in args.modes:
            for rep in range(args.reps):
                for prompt in args.prompts:
                    one_run(mode, prompt, rep)
    else:
        a, b = args.modes
        seq = []
        for pair in range(args.reps // 2):
            seq.extend((a, b, b, a))
        rep_counts = {a: 0, b: 0}
        for prompt in args.prompts:
            rep_counts = {a: 0, b: 0}
            for mode in seq:
                rep = rep_counts[mode]
                rep_counts[mode] += 1
                one_run(mode, prompt, rep)
    jsonl.close()
    summary, rc = summarize(out_dir, args.n_tokens)
    print(json.dumps({"summary": str(out_dir / "summary.json"), "valid": summary["valid"],
                      "invalid": len(summary["invalid"]), "parity": summary["parity"]}, ensure_ascii=False))
    return rc


if __name__ == "__main__":
    sys.exit(main())
