#!/usr/bin/env python3
"""uka-check: one-command merge gate for the uka repo.

Two tiers:

  --cpu   Runs anywhere (no GPU):
            * hygiene     no conflict markers in tracked/untracked files,
                          `git diff --check` + `git diff --cached --check` clean
            * tests       every CPU-safe build/uka-*-test binary must exit 0
                          (HIP-dependent binaries are reported SKIP; --only
                          selects a subset by name/glob)
  --full  Everything in --cpu PLUS all test binaries (GPU ones included) and
          the model gates — designed to be invoked as:
              gpu-run r9700 -- python3 scripts/uka_check.py --full \
                  --model /path/to/model --uka-args "--dflash2 /path ..."
            * parity      rep-0 generated text per prompt sha256-compared
                          against a baseline JSON recorded with
                          --write-baseline (gen-sha256 uses the exact same
                          "stdout before '=== Uka Stats ==='" definition as
                          uka_strict_bench.py's gen_sha256/run records)
            * determinism all --reps runs of a prompt must share
                          (gen sha256, spec steps, accepted drafts) bit-exact;
                          steps/accepted are reported per rep when the stats
                          footer shows speculative decoding

Verdict: a single `UKA-CHECK:` line plus a `UKA-CHECK-JSON:` one-line JSON
block. Exit 0 iff every executed check is PASS (SKIP never fails the gate).

Baseline file (JSON, "format": "uka-check-baseline/v1"):
    {"format": "...", "meta": {bin, model, n_tokens, temp, seed, uka_args,
                               forced_env, created_utc, prompts: {P: text}},
     "results": {prompt_label: {gen_sha256, gen_bytes, decode_tok,
                                spec_tag, steps, accepted, gen_text}}}
"""

from __future__ import annotations

import argparse
import datetime
import fnmatch
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import uka_strict_bench as sb  # noqa: E402  (sha256/parse_stats/prompts reuse)

BASELINE_FORMAT = "uka-check-baseline/v1"

# uka-*-test binaries that call the HIP runtime and cannot pass without a GPU.
# (heuristic source of truth: the CMakeLists comments + hip*() calls in the
# test sources — everything not listed here is host-only)
GPU_TESTS = {
    "uka-exl3-test",
    "uka-sample-test",
    "uka-gdn-verify-test",
    "uka-lmhead-test",
    "uka-treewy-gdn-test",
    "uka-tree-qsa-ple-test",
}

CONFLICT_MARKER_RE = re.compile(rb"^(?:<{7}|>{7}|\|{7}|={7}(?=\s*$))")


def sha256_hex(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# --------------------------------------------------------------------------- #
# Repo hygiene
# --------------------------------------------------------------------------- #


def _git(repo: Path, *args: str) -> tuple[int, str]:
    try:
        p = subprocess.run(["git", "-C", str(repo), *args],
                           capture_output=True, text=True, timeout=60)
        return p.returncode, p.stdout + p.stderr
    except (OSError, subprocess.TimeoutExpired) as e:
        return 127, str(e)


def repo_files(repo: Path) -> list[Path]:
    """Tracked + untracked (non-ignored) files; falls back to a tree walk."""
    out: list[Path] = []
    rc, s = _git(repo, "ls-files", "-z")
    if rc == 0:
        out += [repo / f for f in s.split("\0") if f]
        rc, s = _git(repo, "ls-files", "-z", "--others", "--exclude-standard")
        if rc == 0:
            out += [repo / f for f in s.split("\0") if f]
        return out
    for root, dirs, files in os.walk(repo):
        dirs[:] = [d for d in dirs if d not in {".git", "build"}]
        for f in files:
            out.append(Path(root) / f)
    return out


def check_conflict_markers(repo: Path) -> dict:
    hits = []
    for f in repo_files(repo):
        try:
            head = f.open("rb").read(8192)
        except OSError:
            continue
        if b"\0" in head:  # binary
            continue
        try:
            data = f.read_bytes()
        except OSError:
            continue
        for i, line in enumerate(data.splitlines(), 1):
            if CONFLICT_MARKER_RE.match(line):
                hits.append(f"{f.relative_to(repo)}:{i}: {line[:40].decode('utf-8', 'replace')}")
                if len(hits) >= 20:
                    break
        if len(hits) >= 20:
            break
    if hits:
        return {"status": "FAIL",
                "detail": f"{len(hits)} conflict-marker line(s): " + "; ".join(hits)}
    return {"status": "PASS", "detail": ""}


def check_diff_check(repo: Path) -> dict:
    rc1, out1 = _git(repo, "diff", "--check")
    rc2, out2 = _git(repo, "diff", "--cached", "--check")
    if rc1 == 127:
        return {"status": "SKIP", "detail": "git unavailable"}
    bad = []
    if rc1 != 0 or out1.strip():
        bad.append("git diff --check: " + out1.strip()[:400])
    if rc2 != 0 or out2.strip():
        bad.append("git diff --cached --check: " + out2.strip()[:400])
    if bad:
        return {"status": "FAIL", "detail": " | ".join(bad)}
    return {"status": "PASS", "detail": ""}


# --------------------------------------------------------------------------- #
# Test binaries
# --------------------------------------------------------------------------- #


def discover_test_binaries(build_dir: Path) -> list[Path]:
    """All executable build/uka-*-test files, sorted by name."""
    if not build_dir.is_dir():
        return []
    return sorted(
        (p for p in build_dir.glob("uka-*-test")
         if p.is_file() and os.access(p, os.X_OK)),
        key=lambda p: p.name)


def select_tests(all_tests: list[Path], only: list[str] | None) -> list[Path]:
    if not only:
        return all_tests
    return [t for t in all_tests
            if any(fnmatch.fnmatchcase(t.name, pat) for pat in only)]


def run_test_binary(path: Path, timeout: int, env: dict) -> dict:
    t0 = time.monotonic()
    try:
        p = subprocess.run([str(path)], env=env, capture_output=True,
                           timeout=timeout or None)
        rc, tail = p.returncode, (p.stdout + p.stderr)[-400:]
        timed_out = False
    except subprocess.TimeoutExpired as e:
        rc, tail = -1, ((e.stdout or b"") + (e.stderr or b""))[-400:]
        timed_out = True
    wall = time.monotonic() - t0
    ok = rc == 0 and not timed_out
    return {"name": path.name, "status": "PASS" if ok else "FAIL",
            "rc": rc, "timed_out": timed_out, "wall_s": round(wall, 2),
            "tail": tail.decode("utf-8", "replace")}


def run_tests(build_dir: Path, only: list[str] | None, timeout: int,
              run_gpu: bool, env: dict) -> tuple[dict, list[dict]]:
    """Returns (check, per-test results). run_gpu=False -> GPU tests SKIP."""
    found = discover_test_binaries(build_dir)
    selected = select_tests(found, only)
    unknown = [p for p in (only or [])
               if not any(fnmatch.fnmatchcase(t.name, p) for t in found)]
    results: list[dict] = []
    skipped_gpu = []
    for t in selected:
        if t.name in GPU_TESTS and not run_gpu:
            skipped_gpu.append(t.name)
            results.append({"name": t.name, "status": "SKIP",
                            "detail": "needs GPU (HIP runtime)"})
        else:
            results.append(run_test_binary(t, timeout, env))
    ran = [r for r in results if r["status"] != "SKIP"]
    failed = [r["name"] for r in ran if r["status"] == "FAIL"]
    check = {"status": "PASS", "detail": ""}
    if not selected and not found:
        check = {"status": "FAIL",
                 "detail": f"no uka-*-test binaries in {build_dir} (build first)"}
    elif unknown:
        check = {"status": "FAIL",
                 "detail": f"--only matched nothing: {', '.join(unknown)}"}
    elif not ran and not skipped_gpu:
        check = {"status": "FAIL", "detail": "--only selected 0 test binaries"}
    elif failed:
        check = {"status": "FAIL",
                 "detail": f"{len(failed)}/{len(ran)} failed: {', '.join(failed)}"}
    elif not ran and skipped_gpu:
        check = {"status": "FAIL",
                 "detail": "all selected tests need a GPU (skip in --cpu tier): "
                           + ", ".join(skipped_gpu)}
    else:
        check = {"status": "PASS",
                 "detail": f"{len(ran) - len(failed)}/{len(ran)} passed"
                           + (f", {len(skipped_gpu)} gpu-skip"
                              if skipped_gpu else "")}
    check["skipped_gpu"] = skipped_gpu
    check["matched"] = [t.name for t in selected]
    return check, results


# --------------------------------------------------------------------------- #
# Full tier: generation runs (parity + determinism)
# --------------------------------------------------------------------------- #


def stripped_env(forced: dict) -> tuple[dict, list[str]]:
    """Same env hygiene as uka_strict_bench: no UKA_* leaks into children."""
    stripped = sorted(k for k in os.environ if k.startswith("UKA_"))
    env = {k: v for k, v in os.environ.items() if not k.startswith("UKA_")}
    env.update(forced)
    env.pop("UKA_PROF", None)
    return env, stripped


def gen_cmd(args: argparse.Namespace, prompt: str) -> list[str]:
    return [args.bin, "--model", args.model,
            "--max-tokens", str(args.n_tokens),
            "--temp", str(args.temp), "--seed", str(args.seed)] \
        + shlex.split(args.uka_args) + ["--prompt", prompt]


def run_generation(args: argparse.Namespace, prompts: list[tuple[str, str]],
                   env: dict, runs_dir: Path) -> list[dict]:
    """--reps runs per prompt; records carry strict_bench-compatible fields."""
    runs: list[dict] = []
    for pname, ptext in prompts:
        for rep in range(args.reps):
            cmd = gen_cmd(args, ptext)
            t0 = time.monotonic()
            try:
                p = subprocess.run(cmd, env=env, capture_output=True,
                                   timeout=args.run_timeout or None)
                rc, out_b, err_b = p.returncode, p.stdout, p.stderr
                timed_out = False
            except subprocess.TimeoutExpired as e:
                rc, out_b, err_b = -1, e.stdout or b"", e.stderr or b""
                timed_out = True
            wall = time.monotonic() - t0
            st = sb.parse_stats(out_b)
            ok = (rc == 0 and not timed_out and st["stats_found"]
                  and "decode_tok" in st)
            stem = f"{sb.sanitize(pname)}__rep{rep}"
            (runs_dir / f"{stem}.stdout.txt").write_bytes(out_b)
            (runs_dir / f"{stem}.stderr.txt").write_bytes(err_b)
            rec = {
                "prompt": pname, "rep": rep, "rc": rc,
                "timed_out": timed_out, "wall_s": round(wall, 3), "ok": ok,
                "gen_sha256": sha256_hex(st["gen_text"]),
                "gen_bytes": len(st["gen_text"]),
                "gen_text": st["gen_text"],
                "decode_tok": st.get("decode_tok"),
                "early_eos": (st.get("decode_tok") is not None
                              and st["decode_tok"] < args.n_tokens),
                "spec_tag": st["spec_tag"], "steps": st["steps"],
                "accepted": st["accepted"], "drafts": st["drafts"],
                "stdout_path": str(runs_dir / f"{stem}.stdout.txt"),
                "stderr_path": str(runs_dir / f"{stem}.stderr.txt"),
                "cmd": cmd,
            }
            runs.append(rec)
            tag = f"{pname} rep{rep + 1}/{args.reps}"
            if ok:
                spec = (f" spec={st['spec_tag']} steps={st['steps']}"
                        f" acc={st['accepted']}/{st['drafts']}"
                        if st["spec_tag"] else "")
                print(f"[run] {tag}: {st['decode_tok']} tok sha={rec['gen_sha256'][:12]}{spec}",
                      flush=True)
            else:
                print(f"[run] {tag}: FAILED rc={rc} timeout={timed_out} "
                      f"stats={st['stats_found']}", flush=True)
    return runs


def check_validity(runs: list[dict], n_tokens: int) -> dict:
    bad = [r for r in runs if not r["ok"]]
    short = [r for r in runs if r["ok"] and r["early_eos"]]
    if bad:
        return {"status": "FAIL",
                "detail": f"{len(bad)} run(s) failed (rc!=0/timeout/no stats)"}
    if short:
        s = ",".join(f"{r['prompt']}/rep{r['rep']}:{r['decode_tok']}tok"
                     for r in short)
        return {"status": "FAIL", "detail": f"early EOS: {s} < {n_tokens}"}
    return {"status": "PASS", "detail": ""}


def check_determinism(runs: list[dict], reps: int) -> dict:
    if reps < 2:
        return {"status": "SKIP", "detail": "reps<2"}
    per_prompt: dict[str, list[dict]] = {}
    for r in runs:
        per_prompt.setdefault(r["prompt"], []).append(r)
    wobbles = []
    detail = []
    for pname, rs in per_prompt.items():
        sigs = {(r["gen_sha256"], r["steps"], r["accepted"]) for r in rs}
        rep_s = " ".join(
            f"rep{r['rep']}[sha={r['gen_sha256'][:12]}"
            + (f" steps={r['steps']} acc={r['accepted']}"
               if r["spec_tag"] else "") + "]"
            for r in sorted(rs, key=lambda r: r["rep"]))
        detail.append(f"{pname}: {rep_s}")
        if len(sigs) != 1:
            wobbles.append(pname)
    if wobbles:
        return {"status": "NON-DETERMINISTIC",
                "detail": " | ".join(detail)}
    return {"status": "PASS", "detail": " | ".join(detail)}


def baseline_doc(args: argparse.Namespace, prompts: list[tuple[str, str]],
                 rep0: dict[str, dict], forced_env: dict) -> dict:
    return {
        "format": BASELINE_FORMAT,
        "meta": {
            "bin": args.bin, "model": args.model,
            "n_tokens": args.n_tokens, "temp": str(args.temp),
            "seed": args.seed, "uka_args": shlex.split(args.uka_args),
            "forced_env": forced_env,
            "created_utc": datetime.datetime.now(datetime.timezone.utc)
                            .strftime("%Y-%m-%dT%H:%M:%SZ"),
            "prompts": {p: t for p, t in prompts},
        },
        "results": {
            p: {"gen_sha256": r["gen_sha256"], "gen_bytes": r["gen_bytes"],
                "decode_tok": r["decode_tok"], "spec_tag": r["spec_tag"],
                "steps": r["steps"], "accepted": r["accepted"],
                "gen_text": r["gen_text"].decode("utf-8", "replace")}
            for p, r in rep0.items()},
    }


def load_baseline(path: Path) -> dict | None:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if doc.get("format") != BASELINE_FORMAT or not isinstance(
            doc.get("results"), dict):
        return None
    return doc


def check_parity(rep0: dict[str, dict], prompts: list[tuple[str, str]],
                 baseline_path: Path | None, wrote_baseline: Path | None) -> dict:
    if wrote_baseline is not None and baseline_path is None:
        return {"status": "SKIP",
                "detail": f"baseline recorded -> {wrote_baseline}"}
    if baseline_path is None:
        return {"status": "SKIP", "detail": "no --baseline given"}
    doc = load_baseline(baseline_path)
    if doc is None:
        return {"status": "FAIL",
                "detail": f"cannot read baseline {baseline_path} "
                          f"(not {BASELINE_FORMAT})"}
    base = doc["results"]
    diffs = []
    for pname, ptext in prompts:
        r = rep0.get(pname)
        b = base.get(pname)
        if b is None:
            diffs.append(f"{pname}: no baseline entry")
            continue
        if r is None or not r["ok"]:
            diffs.append(f"{pname}: no valid rep-0 run")
            continue
        meta_p = doc.get("meta", {}).get("prompts", {}).get(pname)
        if meta_p is not None and meta_p != ptext:
            diffs.append(f"{pname}: prompt text differs from baseline")
        if r["gen_sha256"] == b["gen_sha256"]:
            continue
        cand = r["gen_text"]
        ref = b.get("gen_text", "").encode("utf-8")
        d = sb.first_diff(ref, cand) if ref else None
        msg = f"{pname}: sha {r['gen_sha256'][:12]} != baseline {b['gen_sha256'][:12]}"
        if d is not None:
            msg += (f" first diff byte {d} (len {len(ref)} vs {len(cand)})"
                    f" base=...{sb.excerpt(ref, d)}..."
                    f" cand=...{sb.excerpt(cand, d)}...")
        diffs.append(msg)
    if diffs:
        return {"status": "FAIL", "detail": " | ".join(diffs)}
    return {"status": "PASS",
            "detail": f"{len(prompts)} prompt(s) bit-identical to "
                      f"{baseline_path}"}


# --------------------------------------------------------------------------- #
# Verdict
# --------------------------------------------------------------------------- #


def verdict(checks: dict[str, dict]) -> str:
    return ("PASS" if all(c["status"] in ("PASS", "SKIP")
                          for c in checks.values()) else "FAIL")


def emit_verdict(tier: str, checks: dict[str, dict], extra: dict) -> int:
    v = verdict(checks)
    per_check = " ".join(f"{k}={c['status']}" for k, c in checks.items())
    print()
    print(f"UKA-CHECK: {v} tier={tier} {per_check}")
    print("UKA-CHECK-JSON: " + json.dumps(
        {"verdict": v, "tier": tier,
         "checks": {k: {kk: vv for kk, vv in c.items()
                        if kk in ("status", "detail")}
                    for k, c in checks.items()},
         **extra}, ensure_ascii=False))
    return 0 if v == "PASS" else 1


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    tier = ap.add_mutually_exclusive_group(required=True)
    tier.add_argument("--cpu", action="store_true",
                      help="CPU-only gate: hygiene + CPU test binaries")
    tier.add_argument("--full", action="store_true",
                      help="full gate: --cpu + GPU tests + parity + determinism")
    ap.add_argument("--repo", default=".", help="repo/worktree root")
    ap.add_argument("--build-dir", default=None,
                    help="default <repo>/build")
    ap.add_argument("--only", nargs="+", default=None, metavar="PAT",
                    help="test-binary names/globs to run (e.g. uka-bandit-test)")
    ap.add_argument("--test-timeout", type=int, default=300,
                    help="per-test-binary timeout seconds (0 = none)")
    # full tier
    ap.add_argument("--bin", default=None, help="uka binary (default <build>/uka)")
    ap.add_argument("--model", default=None, help="model dir (--full)")
    ap.add_argument("--prompts", nargs="+", default=list(sb.PROMPT_PRESETS),
                    help=f"prompt presets: {', '.join(sb.PROMPT_PRESETS)}")
    ap.add_argument("--prompts-file", default=None,
                    help="one prompt per line ('label<TAB>text' ok)")
    ap.add_argument("--n-tokens", type=int, default=192)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--temp", default="0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--uka-args", default="",
                    help="extra argv for every uka run (drafter/spec flags)")
    ap.add_argument("--env", action="append", default=[], metavar="K=V",
                    help="env forced onto every uka run (repeatable)")
    ap.add_argument("--baseline", default=None, metavar="FILE",
                    help="baseline JSON to sha256-compare rep-0 outputs against")
    ap.add_argument("--write-baseline", default=None, metavar="FILE",
                    help="record rep-0 outputs into a baseline JSON")
    ap.add_argument("--run-timeout", type=int, default=0,
                    help="per-run timeout seconds (0 = none)")
    ap.add_argument("--out", default="uka_check_out",
                    help="artifact dir (runs.jsonl, runs/, summary.json)")
    args = ap.parse_args(argv)

    repo = Path(args.repo).resolve()
    build_dir = Path(args.build_dir).resolve() if args.build_dir \
        else repo / "build"
    args.bin = args.bin or str(build_dir / "uka")

    checks: dict[str, dict] = {}
    extra: dict = {"build_dir": str(build_dir), "repo": str(repo)}

    # ---- tier-1 checks -------------------------------------------------- #
    checks["conflict-markers"] = check_conflict_markers(repo)
    checks["diff-check"] = check_diff_check(repo)
    print(f"[hygiene] conflict-markers: {checks['conflict-markers']['status']} "
          f"{checks['conflict-markers']['detail']}")
    print(f"[hygiene] diff-check: {checks['diff-check']['status']} "
          f"{checks['diff-check']['detail']}")

    child_env, stripped = stripped_env({})
    checks["tests"], test_results = run_tests(
        build_dir, args.only, args.test_timeout, run_gpu=args.full, env=child_env)
    for r in test_results:
        d = r.get("detail", "")
        line = f"[test] {r['name']}: {r['status']}"
        if r["status"] == "FAIL":
            tail = r.get("tail", "").strip().replace("\n", " | ")[-200:]
            line += f" rc={r['rc']}" + (f" {tail}" if tail else "")
        elif r["status"] == "SKIP":
            line += f" ({d})"
        print(line, flush=True)
    print(f"[tests] {checks['tests']['status']} {checks['tests']['detail']}")
    extra["test_results"] = [{k: v for k, v in r.items() if k != "tail"}
                             for r in test_results]

    if args.cpu:
        return emit_verdict("cpu", checks, extra)

    # ---- tier-2 checks -------------------------------------------------- #
    if not args.model:
        ap.error("--full requires --model")
    prompts: list[tuple[str, str]] = []
    if args.prompts_file:
        for line in Path(args.prompts_file).read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            if "\t" in line:
                lab, txt = line.split("\t", 1)
                prompts.append((lab.strip(), txt))
            else:
                prompts.append((f"F{len(prompts) + 1}", line))
    else:
        for name in args.prompts:
            if name not in sb.PROMPT_PRESETS:
                ap.error(f"unknown prompt preset {name!r}")
            prompts.append((name, sb.PROMPT_PRESETS[name]))
    if not prompts:
        ap.error("no prompts selected")

    forced_env = {}
    for kv in args.env:
        if "=" not in kv:
            ap.error(f"--env expects K=V, got {kv!r}")
        k, v = kv.split("=", 1)
        forced_env[k] = v
    if "UKA_PROF" in forced_env:
        ap.error("UKA_PROF may not be forced on for the gate")
    gen_env, stripped = stripped_env(forced_env)
    extra["stripped_inherited_env"] = stripped
    extra["forced_env"] = forced_env

    out_dir = Path(args.out)
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    runs = run_generation(args, prompts, gen_env, runs_dir)
    jsonl = (r for r in runs)
    with open(out_dir / "runs.jsonl", "w", encoding="utf-8") as f:
        for r in jsonl:
            f.write(json.dumps({k: v for k, v in r.items()
                                if k != "gen_text"},
                               ensure_ascii=False) + "\n")

    checks["runs"] = check_validity(runs, args.n_tokens)
    checks["determinism"] = check_determinism(
        [r for r in runs if r["ok"]], args.reps)

    rep0 = {r["prompt"]: r for r in runs if r["rep"] == 0}
    wrote = None
    if args.write_baseline:
        wrote = Path(args.write_baseline)
        doc = baseline_doc(args, prompts, rep0, forced_env)
        wrote.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
        print(f"[baseline] wrote {wrote} ({len(rep0)} prompt entries)")
    checks["parity"] = check_parity(
        rep0, prompts,
        Path(args.baseline) if args.baseline else None, wrote)

    summary = {"verdict": verdict(checks), "checks": checks, "extra": extra,
               "runs": [{k: (v.decode("utf-8", "replace")
                             if k == "gen_text" else v)
                         for k, v in r.items()} for r in runs]}
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    return emit_verdict("full", checks, extra)


if __name__ == "__main__":
    sys.exit(main())
