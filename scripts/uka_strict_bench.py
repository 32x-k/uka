#!/usr/bin/env python3
"""Strict benchmark harness for uka speculative-decoding configs.

Re-runs past benchmark mistakes as impossible-by-construction:

  1. PARITY      Every config's full generated text (stdout up to the
                 "=== Uka Stats ===" footer) is sha256-compared byte-exact
                 against the baseline config. First differing byte offset
                 and an excerpt are reported on mismatch.
  2. DETERMINISM With --temp 0, all reps of one (config, prompt) must share
                 identical (text sha256, spec steps, accepted drafts).
                 Any wobble is reported as NON-DETERMINISTIC.
  3. FULL_LEN    A run that produced fewer tokens than --n-tokens (early
                 EOS) is marked invalid and disqualifies the cell.
  4. ENV         Inherited UKA_* variables are stripped from every child
                 env (UKA_PROF can never leak in from the shell), a common
                 --env / --common-args set is forced onto all configs, and
                 each config's env delta is recorded in the report.

All metrics are parsed from real uka stdout — no estimates.

Configs are presets (see CONFIG_PRESETS) or custom via repeatable
  --config "name | ENV=1 ENV2=2 | --flag1 v1 --flag2"
Placeholders {dflash2} {mtp} {exl3} {mmproj} in preset args are filled from
--dflash2-dir / --mtp-path / --exl3-dir / --mmproj.

Example:
    python3 scripts/uka_strict_bench.py \
        --bin ./build/uka --model /path/to/UD-Q4_K_XL \
        --configs linear linear_bandit tree_n8 \
        --dflash2-dir /path/to/dflash2 \
        --common-args "--kv-int8 --hot-uniform --hot-experts 150" \
        --env HSA_USERPTR_FOR_PAGED_MEM=0 \
        --prompts P1 P2 P3 --n-tokens 192 --reps 3 --gpu-run r9700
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

# --------------------------------------------------------------------------- #
# Presets
# --------------------------------------------------------------------------- #

PROMPT_PRESETS = {
    # P1: Japanese general knowledge
    "P1": "日本の神話における稲荷神について簡潔に説明してください。",
    # P2: code generation
    "P2": "Write a Rust function `fn quicksort<T: Ord>(v: &mut [T])` and "
          "briefly explain its average-case complexity.",
    # P3: technical document / math
    "P3": "Explain the derivation of the softmax cross-entropy gradient and "
          "why the log-sum-exp trick is needed for numerical stability.",
}

# name -> {"args": [...], "env": {...}}  ({}-placeholders filled from CLI)
CONFIG_PRESETS = {
    "linear":        {"args": [], "env": {}},                       # baseline decode
    "linear_bandit": {"args": ["--dflash2", "{dflash2}"],
                      "env": {"UKA_BANDIT_SPEC": "1"}},
    "linear_k7":     {"args": ["--dflash2", "{dflash2}",
                               "--dflash2-drafts", "7"],
                      "env": {"UKA_BANDIT_SPEC": "0"}},
    "tree_n8":       {"args": ["--dflash2", "{dflash2}", "--tree-spec", "8"],
                      "env": {}},
    "tree_n16":      {"args": ["--dflash2", "{dflash2}", "--tree-spec", "16"],
                      "env": {}},
    "expert_aware":  {"args": ["--dflash2", "{dflash2}", "--tree-spec", "16"],
                      "env": {"UKA_EXPERT_AWARE": "1"}},
    "hybridspec":    {"args": ["--exl3", "{exl3}"],
                      "env": {"UKA_HYBRID_SPEC": "1"}},
    "suffix":        {"args": ["--suffix-draft"],
                      "env": {"UKA_SUFFIX_DRAFT": "1"}},
}

STATS_MARKER = "\n\n=== Uka Stats ===\n"

PREFILL_RE = re.compile(
    r"Prefill:\s*(\d+)\s*tok in\s*([\d.eE+-]+)\s*s\s*\(([\d.eE+-]+)\s*tok/s\)")
DECODE_RE = re.compile(
    r"Decode\s*:\s*(\d+)\s*tok in\s*([\d.eE+-]+)\s*s\s*\(([\d.eE+-]+)\s*tok/s\)")
SPEC_RE = re.compile(
    r"^([A-Za-z0-9/]+)\s*:\s*(\d+)\s*steps,\s*accepted\s*(\d+)/(\d+)\s*drafts"
    r"\s*\(([\d.eE+-]+)%\),\s*avg\s*([\d.eE+-]+)\s*tok/step", re.M)
OFFSPINE_RE = re.compile(
    r"off-spine:\s*(\d+)/(\d+)\s*accepted draft tokens.*?\(([\d.eE+-]+)%\)")

# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def sha256_hex(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def parse_config_spec(spec: str) -> tuple[str, dict, list]:
    """'name | ENV=1 ENV2=2 | --flag v' -> (name, env, args)."""
    parts = [p.strip() for p in spec.split("|")]
    if not parts or not parts[0]:
        raise ValueError(f"bad --config spec (empty name): {spec!r}")
    name = parts[0]
    env = {}
    if len(parts) > 1 and parts[1]:
        for tok in shlex.split(parts[1]):
            if "=" not in tok:
                raise ValueError(f"bad env assignment {tok!r} in --config {spec!r}")
            k, v = tok.split("=", 1)
            env[k] = v
    args = shlex.split(parts[2]) if len(parts) > 2 and parts[2] else []
    return name, env, args


def first_diff(a: bytes, b: bytes) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    if len(a) != len(b):
        return min(len(a), len(b))
    return None


def excerpt(b: bytes, pos: int, ctx: int = 28) -> str:
    lo = max(0, pos - ctx)
    hi = min(len(b), pos + ctx)
    return b[lo:hi].decode("utf-8", errors="replace")


def sanitize(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)[:80]


def fmt3(med: float | None, lo: float | None, hi: float | None) -> str:
    if med is None:
        return "-"
    return f"{med:.2f} ({lo:.2f}/{hi:.2f})"


# --------------------------------------------------------------------------- #
# Stats parsing
# --------------------------------------------------------------------------- #


def parse_stats(stdout: bytes) -> dict:
    """Split generated text from the '=== Uka Stats ===' footer and parse it."""
    text = stdout.decode("utf-8", errors="replace")
    if STATS_MARKER in text:
        gen_text, stats = text.split(STATS_MARKER, 1)
    else:
        gen_text, stats = text, ""
    out = {"gen_text": gen_text.encode("utf-8"), "stats_found": bool(stats)}
    m = PREFILL_RE.search(stats)
    if m:
        out.update(prefill_tok=int(m.group(1)), prefill_s=float(m.group(2)),
                   prefill_tps=float(m.group(3)))
    m = DECODE_RE.search(stats)
    if m:
        out.update(decode_tok=int(m.group(1)), decode_s=float(m.group(2)),
                   decode_tps=float(m.group(3)))
    m = SPEC_RE.search(stats)
    if m:
        out.update(spec_tag=m.group(1), steps=int(m.group(2)),
                   accepted=int(m.group(3)), drafts=int(m.group(4)),
                   accept_pct=float(m.group(5)), avg_tok_step=float(m.group(6)))
    else:
        out.update(spec_tag=None, steps=0, accepted=0, drafts=0,
                   accept_pct=None, avg_tok_step=None)
    m = OFFSPINE_RE.search(stats)
    out["offspine_pct"] = float(m.group(3)) if m else None
    return out


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin", required=True, help="path to the uka binary")
    ap.add_argument("--model", required=True, help="model directory (-m)")
    ap.add_argument("--configs", nargs="+", default=["linear"],
                    help=f"preset names: {', '.join(CONFIG_PRESETS)}")
    ap.add_argument("--config", action="append", default=[], metavar="SPEC",
                    help="custom config: 'name | ENV=1 ENV2=2 | --flag v'")
    ap.add_argument("--baseline", default=None,
                    help="parity baseline config (default: 'linear' if present, else first)")
    ap.add_argument("--prompts", nargs="+", default=list(PROMPT_PRESETS),
                    help=f"prompt presets: {', '.join(PROMPT_PRESETS)}")
    ap.add_argument("--prompts-file", default=None,
                    help="one prompt per line ('# comment' ok; 'label<TAB>text' gives a label)")
    ap.add_argument("--n-tokens", type=int, default=192)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--temp", default="0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--common-args", default="",
                    help="argv forced onto EVERY config (e.g. '--kv-int8 --hot-uniform')")
    ap.add_argument("--env", action="append", default=[], metavar="K=V",
                    help="env var forced onto EVERY run (repeatable)")
    ap.add_argument("--dflash2-dir", default=None, help="fills {dflash2}")
    ap.add_argument("--mtp-path", default=None, help="fills {mtp}")
    ap.add_argument("--exl3-dir", default=None, help="fills {exl3}")
    ap.add_argument("--mmproj", default=None, help="fills {mmproj}")
    ap.add_argument("--gpu-run", choices=["none", "r9700", "all"], default="none")
    ap.add_argument("--run-timeout", type=int, default=0,
                    help="per-run timeout seconds (0 = none)")
    ap.add_argument("--out", default="strict_bench_out")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the command/env plan without executing")
    args = ap.parse_args()

    # ---- prompts ------------------------------------------------------- #
    prompts: list[tuple[str, str]] = []
    if args.prompts_file:
        for line in Path(args.prompts_file).read_text(encoding="utf-8").splitlines():
            line = line.strip("\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            if "\t" in line:
                label, text = line.split("\t", 1)
                prompts.append((label.strip(), text))
            else:
                prompts.append((f"F{len(prompts) + 1}", line))
    else:
        for name in args.prompts:
            if name not in PROMPT_PRESETS:
                ap.error(f"unknown prompt preset {name!r} "
                         f"(choose from {', '.join(PROMPT_PRESETS)} or --prompts-file)")
            prompts.append((name, PROMPT_PRESETS[name]))
    if not prompts:
        ap.error("no prompts selected")

    # ---- configs ------------------------------------------------------- #
    fill = {"dflash2": args.dflash2_dir, "mtp": args.mtp_path,
            "exl3": args.exl3_dir, "mmproj": args.mmproj}

    PLACEHOLDER_OPTS = {"dflash2": "--dflash2-dir", "mtp": "--mtp-path",
                        "exl3": "--exl3-dir", "mmproj": "--mmproj"}

    def fill_args(argv: list[str], cname: str) -> list[str]:
        def sub(m: re.Match) -> str:
            key = m.group(1)
            if key not in fill:
                ap.error(f"config {cname!r}: unknown placeholder {{{key}}}")
            if fill[key] is None:
                ap.error(f"config {cname!r} needs {{{key}}} -> pass "
                         f"{PLACEHOLDER_OPTS[key]}")
            return fill[key]
        return [re.sub(r"\{(\w+)\}", sub, a) for a in argv]

    configs: dict[str, dict] = {}
    for name in args.configs:
        if name not in CONFIG_PRESETS:
            ap.error(f"unknown config preset {name!r} "
                     f"(choose from {', '.join(CONFIG_PRESETS)} or --config)")
        p = CONFIG_PRESETS[name]
        configs[name] = {"args": fill_args(list(p["args"]), name),
                         "env": dict(p["env"])}
    for spec in args.config:
        name, env, cargs = parse_config_spec(spec)
        configs[name] = {"args": fill_args(cargs, name), "env": env}
    if not configs:
        ap.error("no configs selected")

    baseline = args.baseline or ("linear" if "linear" in configs
                               else next(iter(configs)))
    if baseline not in configs:
        ap.error(f"--baseline {baseline!r} is not among the configs")

    # ---- forced env / common args -------------------------------------- #
    forced_env = {}
    for kv in args.env:
        if "=" not in kv:
            ap.error(f"--env expects K=V, got {kv!r}")
        k, v = kv.split("=", 1)
        forced_env[k] = v
    if "UKA_PROF" in forced_env:
        ap.error("UKA_PROF may not be forced on for benchmarks")
    common_args = shlex.split(args.common_args)

    # stripped inherited UKA_* vars (gate 4: nothing leaks in by accident)
    stripped = sorted(k for k in os.environ if k.startswith("UKA_"))
    base_env = {k: v for k, v in os.environ.items() if not k.startswith("UKA_")}

    def child_env(cfg_env: dict) -> dict:
        env = dict(base_env)
        env.update(forced_env)
        env.update(cfg_env)
        env.pop("UKA_PROF", None)          # belt & suspenders
        return env

    # ---- plan ---------------------------------------------------------- #
    out_dir = Path(args.out)
    runs_dir = out_dir / "runs"
    runs: list[dict] = []

    def plan_cmd(cfg: dict, prompt: str) -> list[str]:
        cmd = [args.bin, "--model", args.model,
               "--max-tokens", str(args.n_tokens),
               "--temp", str(args.temp), "--seed", str(args.seed)]
        cmd += common_args + cfg["args"]
        cmd += ["--prompt", prompt]
        if args.gpu_run != "none":
            cmd = ["gpu-run", args.gpu_run, "--"] + cmd
        return cmd

    if args.dry_run:
        print("# dry-run: command plan")
        print(f"# stripped inherited UKA_* vars: {stripped or 'none'}")
        print(f"# forced env: {forced_env or 'none'}")
        print(f"# common args: {common_args or 'none'}")
        for pname, ptext in prompts:
            for cname, cfg in configs.items():
                env = child_env(cfg["env"])
                delta = {k: v for k, v in cfg["env"].items()}
                env_str = " ".join(f"{k}={shlex.quote(v)}" for k, v in
                                   sorted(delta.items()))
                cmd = plan_cmd(cfg, ptext)
                print(f"[{pname} x {cname}] "
                      + (env_str + " " if env_str else "")
                      + " ".join(shlex.quote(c) for c in cmd))
                assert "UKA_PROF" not in env
        return 0

    runs_dir.mkdir(parents=True, exist_ok=True)
    jsonl_fp = open(out_dir / "runs.jsonl", "w", encoding="utf-8")

    # ---- execute -------------------------------------------------------- #
    for pname, ptext in prompts:
        for cname, cfg in configs.items():
            env = child_env(cfg["env"])
            for rep in range(args.reps):
                cmd = plan_cmd(cfg, ptext)
                t0 = time.monotonic()
                try:
                    proc = subprocess.run(
                        cmd, env=env, capture_output=True,
                        timeout=args.run_timeout or None)
                    rc, out_b, err_b = proc.returncode, proc.stdout, proc.stderr
                    timed_out = False
                except subprocess.TimeoutExpired as e:
                    rc, out_b, err_b = -1, e.stdout or b"", e.stderr or b""
                    timed_out = True
                wall = time.monotonic() - t0

                st = parse_stats(out_b)
                ok = (rc == 0 and not timed_out and st["stats_found"]
                      and "decode_tok" in st)
                rec = {
                    "config": cname, "prompt": pname, "rep": rep,
                    "rc": rc, "timed_out": timed_out, "wall_s": round(wall, 3),
                    "ok": ok, "gen_sha256": sha256_hex(st["gen_text"]),
                    "gen_bytes": len(st["gen_text"]),
                    "decode_tok": st.get("decode_tok"),
                    "decode_s": st.get("decode_s"),
                    "decode_tps": st.get("decode_tps"),
                    "prefill_tok": st.get("prefill_tok"),
                    "prefill_tps": st.get("prefill_tps"),
                    "spec_tag": st["spec_tag"], "steps": st["steps"],
                    "accepted": st["accepted"], "drafts": st["drafts"],
                    "accept_pct": st["accept_pct"],
                    "avg_tok_step": st["avg_tok_step"],
                    "offspine_pct": st["offspine_pct"],
                    "early_eos": (st.get("decode_tok") is not None
                                 and st["decode_tok"] < args.n_tokens),
                    "env_delta": dict(cfg["env"]),
                    "cmd": cmd,
                }
                tag = f"{cname} x {pname} rep{rep + 1}/{args.reps}"
                stem = f"{sanitize(cname)}__{sanitize(pname)}__rep{rep}"
                (runs_dir / f"{stem}.stdout.txt").write_bytes(out_b)
                (runs_dir / f"{stem}.stderr.txt").write_bytes(err_b)
                rec["stdout_path"] = str(runs_dir / f"{stem}.stdout.txt")
                rec["stderr_path"] = str(runs_dir / f"{stem}.stderr.txt")
                runs.append(rec)
                jsonl_fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
                jsonl_fp.flush()
                if ok:
                    print(f"[run] {tag}: {st['decode_tok']} tok "
                          f"{st['decode_tps']:.2f} tok/s "
                          f"steps={st['steps']} acc={st['accepted']}",
                          flush=True)
                else:
                    print(f"[run] {tag}: FAILED rc={rc} "
                          f"timeout={timed_out} stats={st['stats_found']}",
                          flush=True)
    jsonl_fp.close()

    # ---- gates ---------------------------------------------------------- #
    def cell(pname: str, cname: str) -> list[dict]:
        return [r for r in runs
                if r["prompt"] == pname and r["config"] == cname]

    gates: dict[str, dict[str, dict]] = {}
    diff_reports: list[str] = []
    env_ok = True  # child_env() guarantees it; asserted per-run below anyway
    for pname, _ in prompts:
        gates[pname] = {}
        base_runs = cell(pname, baseline)
        base_ok = [r for r in base_runs if r["ok"]]
        base_text = None
        if base_ok:
            base_text = Path(base_ok[0]["stdout_path"]).read_bytes()
            t = base_text.decode("utf-8", errors="replace")
            if STATS_MARKER in t:
                base_text = t.split(STATS_MARKER, 1)[0].encode("utf-8")

        for cname in configs:
            rs = cell(pname, cname)
            g = {}
            # FULL_LEN / run validity
            bad = [r for r in rs if not r["ok"]]
            short = [r for r in rs if r["ok"] and r["early_eos"]]
            if bad:
                g["full_len"] = ("FAIL",
                    f"{len(bad)} run(s) failed (rc!=0/timeout/no stats)")
            elif short:
                reps_s = ",".join(
                    f"rep{r['rep']}:{r['decode_tok']}tok" for r in short)
                g["full_len"] = ("FAIL",
                    f"early EOS: {reps_s} < {args.n_tokens}")
            else:
                g["full_len"] = ("PASS", "")
            # DETERMINISM
            if bad:
                g["determinism"] = ("FAIL", "run(s) failed")
            else:
                sigs = {(r["gen_sha256"], r["steps"], r["accepted"])
                        for r in rs}
                if len(sigs) == 1:
                    g["determinism"] = ("PASS", "")
                else:
                    detail = "; ".join(
                        f"rep{r['rep']}: sha={r['gen_sha256'][:12]} "
                        f"steps={r['steps']} acc={r['accepted']}"
                        for r in rs)
                    g["determinism"] = ("NON-DETERMINISTIC", detail)
            # PARITY vs baseline
            ok_rs = [r for r in rs if r["ok"]]
            if cname == baseline:
                g["parity"] = ("BASELINE", "")
            elif base_text is None:
                g["parity"] = ("SKIP", "no valid baseline run")
            elif not ok_rs:
                g["parity"] = ("SKIP", "no valid run")
            else:
                cand = Path(ok_rs[0]["stdout_path"]).read_bytes()
                t = cand.decode("utf-8", errors="replace")
                if STATS_MARKER in t:
                    cand = t.split(STATS_MARKER, 1)[0].encode("utf-8")
                d = first_diff(base_text, cand)
                if d is None:
                    g["parity"] = ("PASS", "")
                else:
                    g["parity"] = ("FAIL", f"first diff at byte {d}")
                    diff_reports.append(
                        f"PARITY FAIL [{cname} vs {baseline} @ {pname}] "
                        f"first diff byte {d} "
                        f"(len {len(base_text)} vs {len(cand)})\n"
                        f"  baseline: ...{excerpt(base_text, d)}...\n"
                        f"  {cname}: ...{excerpt(cand, d)}...")
            gates[pname][cname] = g

    # env gate: verify structurally what we enforced
    for r in runs:
        if "UKA_PROF" in r["env_delta"]:
            env_ok = False
    env_detail = (f"stripped inherited: {stripped or 'none'}; "
                  f"forced: {forced_env or 'none'}; "
                  f"common args: {common_args or 'none'}")

    def cell_pass(g: dict) -> bool:
        return (g["full_len"][0] == "PASS"
                and g["determinism"][0] == "PASS"
                and g["parity"][0] in ("PASS", "BASELINE"))

    overall = (env_ok
               and all(cell_pass(g) for p in gates.values() for g in p.values()))

    # ---- report --------------------------------------------------------- #
    lines = []
    lines.append(f"# uka strict bench — {'PASS' if overall else 'FAIL'}")
    lines.append("")
    lines.append(f"- bin: `{args.bin}`  model: `{args.model}`")
    lines.append(f"- n_tokens={args.n_tokens} reps={args.reps} "
                 f"temp={args.temp} seed={args.seed} gpu_run={args.gpu_run}")
    lines.append(f"- baseline: `{baseline}`")
    lines.append(f"- ENV gate: {'PASS' if env_ok else 'FAIL'} — {env_detail}")
    lines.append("")
    lines.append("| config | argv delta | env delta |")
    lines.append("| :--- | :--- | :--- |")
    for cname, cfg in configs.items():
        a = " ".join(cfg["args"]) or "-"
        e = " ".join(f"{k}={v}" for k, v in sorted(cfg["env"].items())) or "-"
        lines.append(f"| {cname} | `{a}` | `{e}` |")
    lines.append("")

    for pname, ptext in prompts:
        base_ok = [r for r in cell(pname, baseline) if r["ok"]]
        base_med = (statistics.median(r["decode_tps"] for r in base_ok)
                    if base_ok else None)
        lines.append(f"## {pname}: {ptext[:72]}")
        lines.append("")
        lines.append("| config | decode tok/s med (min/max) | prefill tok/s "
                     "| avg tok/step | steps | accepted | off-spine % "
                     "| vs base | PARITY | DETERMINISM | FULL_LEN |")
        lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- "
                     "| :--- | :--- | :--- | :--- |")
        for cname in configs:
            rs = [r for r in cell(pname, cname) if r["ok"]]
            g = gates[pname][cname]
            if rs:
                tps = [r["decode_tps"] for r in rs]
                med = statistics.median(tps)
                pf = statistics.median(r["prefill_tps"] for r in rs
                                       if r["prefill_tps"] is not None)
                avg_step = next((r["avg_tok_step"] for r in rs
                                 if r["avg_tok_step"] is not None), None)
                steps = next((r["steps"] for r in rs), 0)
                acc = next((r["accepted"] for r in rs), 0)
                off = next((r["offspine_pct"] for r in rs
                            if r["offspine_pct"] is not None), None)
                ratio = (f"{100.0 * med / base_med:.1f}%"
                         if base_med and cname != baseline else "-")
                row = [cname, fmt3(med, min(tps), max(tps)),
                       f"{pf:.1f}" if pf else "-",
                       f"{avg_step:.2f}" if avg_step else "-",
                       str(steps), str(acc),
                       f"{off:.1f}" if off is not None else "-", ratio]
            else:
                row = [cname, "RUN-FAIL", "-", "-", "-", "-", "-", "-"]
            row += [g["parity"][0], g["determinism"][0], g["full_len"][0]]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")

    fails = []
    for pname in gates:
        for cname, g in gates[pname].items():
            for gate, (st, msg) in g.items():
                if st not in ("PASS", "BASELINE", "SKIP"):
                    fails.append(f"- [{pname} x {cname}] {gate}: {st} {msg}")
                elif st == "SKIP":
                    fails.append(f"- [{pname} x {cname}] {gate}: SKIP ({msg})")
    if fails:
        lines.append("## Failures / skips")
        lines.append("")
        lines += fails
        lines.append("")
    if diff_reports:
        lines.append("## Parity diffs")
        lines.append("")
        lines += ["```\n" + d + "\n```" for d in diff_reports]
        lines.append("")

    report_md = "\n".join(lines)
    report_json = {
        "meta": {
            "bin": args.bin, "model": args.model,
            "n_tokens": args.n_tokens, "reps": args.reps,
            "temp": args.temp, "seed": args.seed,
            "gpu_run": args.gpu_run, "baseline": baseline,
            "forced_env": forced_env, "common_args": common_args,
            "stripped_inherited_env": stripped,
            "configs": {c: {"args": v["args"], "env": v["env"]}
                        for c, v in configs.items()},
            "prompts": {p: t for p, t in prompts},
        },
        "gates": gates, "env_gate": {"status": "PASS" if env_ok else "FAIL",
                                     "detail": env_detail},
        "runs": runs, "overall": "PASS" if overall else "FAIL",
    }
    (out_dir / "report.md").write_text(report_md + "\n", encoding="utf-8")
    (out_dir / "report.json").write_text(
        json.dumps(report_json, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")

    print()
    print(report_md)
    print(f"\nartifacts: {out_dir}/report.md, report.json, runs.jsonl, runs/")
    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())
