#!/usr/bin/env python3
"""uka-check: one-command merge gate for the uka repo.

Two tiers:

  --cpu   Runs anywhere (no GPU):
            * build       `ninja -C <build>` must succeed so tests never run
                          against a stale binary (mtime fallback when ninja
                          is absent; --no-build to skip)
            * hygiene     no conflict markers in tracked/untracked files,
                          `git diff --check`, `--cached --check`, and
                          `git diff --check <merge-base>...HEAD` (--base,
                          default main) all clean
            * tests       every CPU-safe build/uka-*-test binary must exit 0
                          (HIP-dependent binaries are reported SKIP; --only
                          selects a subset by name/glob)
  --full  Everything in --cpu PLUS all test binaries (GPU ones included) and
          the model gates. Invoke through gpu-run, e.g.:
              gpu-run r9700 -- python3 scripts/uka_check.py --full \
                  --model /path/to/model --uka-args "--dflash2 /path ..."
          Models that need the 8060S (e.g. EXL3 cold experts on UMA) must be
          gated with `gpu-run all -- ...`, NOT `gpu-run r9700 --`.
            * runs        every run must exit 0, emit the stats footer and
                          produce exactly --n-tokens tokens
            * determinism all --reps runs of one (config, prompt) must share
                          (gen sha256, spec steps, accepted drafts) bit-exact;
                          steps/accepted are reported per rep when the stats
                          footer shows speculative decoding. The gate pins
                          UKA_BANDIT_SPEC=0 in its standard forced env — it
                          measures the deterministic spec path on purpose.
                          With --env UKA_BANDIT_SPEC=1 the bandit controller
                          is adaptive/timing-dependent by design, so the
                          check runs as `determinism-bandit`: generated text
                          must still be bit-identical across reps, while
                          steps/accepted are logged as informational
                          variance (min/max/mean), never required equal.
            * spec-parity with --uka-args (drafter flags) present, the same
                          prompts are also run without drafter flags. Both use
                          --target-args. At --temp 0, generated text must
                          be bit-identical (lossless
                          speculation guarantee). MANDATORY on --full: no
                          --uka-args -> FAIL (SKIP only exists on --cpu,
                          where model checks don't run anyway)
            * parity      rep-0 generated text per prompt sha256-compared
                          against THE CANONICAL BASELINE, always read as
                          `git show <base>:uka-check-baseline/v1.json` —
                          a branch cannot smuggle in its own copy. Baseline
                          metadata (model, target_args, uka_args, n_tokens, temp,
                          seed, forced + stripped UKA_* env) AND provenance
                          (recorded git_commit must be an ancestor of
                          --base; branch must be main) are validated first.
                          MANDATORY on --full: no canonical baseline on
                          main -> FAIL. gen_sha256 uses the same "stdout
                          before '=== Uka Stats ==='" definition as
                          uka_strict_bench.py.
                          Two bindings make the comparison trustworthy:
                          - APPROVAL: sha256(<base>:v1.json bytes) must equal
                            the sha256 in the human-owned anchor file
                            (ANCHOR_PATH, outside the repository by default).
                            Missing/tampered/mismatched anchor -> the parity
                            compare still runs but is ADVISORY (WARN) and
                            never affects the verdict.
                          - PLACEMENT: baseline meta pins the hot-expert
                            profile (path + sha256) and the load-time
                            placement fingerprint. Every run is forced to
                            UKA_HOT_PROFILE=<that profile>; the fingerprint
                            parsed from run stderr differing from the
                            baseline's -> NOT_COMPARABLE (placement drift),
                            never PASS/FAIL.
            * parity-advisory
                          --baseline <other-path> is rejected outright unless
                          --advisory-baseline is passed; then it is compared
                          as WARN-only and never affects the verdict

The ONLY valid gate invocation is the bootstrap mode:

    python3 scripts/uka_check.py --gate --full --model ... [args]
    gpu-run r9700 -- python3 scripts/uka_check.py --gate --full ...

`--gate` extracts `<base>:scripts/uka_check.py` and
`<base>:scripts/uka_strict_bench.py` via `git show` into
<repo>/.gate-bootstrap/ and runs THAT copy — the branch cannot weaken or
delete the checks it is being measured by. Running --cpu/--full directly
on the worktree copy is for development and the fixture tests only.

Policy checks (both tiers):

  * tier      the required tier is derived — never guessed — from
              `git diff --name-only <merge-base>...HEAD` plus worktree and
              untracked changes: any change under src/, include/ or to
              CMakeLists.txt requires --full; scripts/docs-only diffs are
              fine under --cpu. --cpu on a full-required diff reports
              REQUIRES-FULL and fails the verdict.
  * gate-policy
              a diff that touches this harness, the strict-bench module it
              reuses, any *baseline*.json, or merge-rule docs (AGENTS.md,
              .devin/) is never eligible for auto-merge: the check reports
              HUMAN-REVIEW and fails the verdict until a human merges by hand.

Baseline updates are human-only and two-step:

  1. an agent may only PROPOSE: --propose-baseline writes
     uka-check-baseline/v1.proposed.json (never v1.json) with
     human_approved:false baked into meta;
  2. a human on a host terminal runs scripts/uka_baseline_approve.py —
     it refuses under AGENT_ENV/T3_AGENT_SANDBOX_PROFILE or a non-TTY,
     shows the proposal's meta + full gen_text + bound profile sha256 +
     placement fingerprint, requires typing "approve", then atomically
     promotes v1.proposed.json -> v1.json and writes the anchor file
     {sha256(v1.json), approved_utc}. The human commits v1.json.

On a legit fp-order change that makes parity FAIL, the escape path is:
rerun with --quality-report, review <out>/quality_report.json (token
agreement / first-diff stats per prompt), and — only after human
approval — record a new baseline on main. Never silently re-baseline.

Env: every inherited UKA_* variable is stripped from generation children so
config can never leak in from the shell (UKA_PROF is always dropped). Pass
configuration the child actually needs explicitly with repeated
  --env KEY=VAL        e.g. --env UKA_PIN_CHUNKS=4

Verdict: a single `UKA-CHECK:` line plus a `UKA-CHECK-JSON:` one-line JSON
block. Exit 0 iff every executed check is PASS (SKIP never fails the gate).

Baseline file (JSON, "format": "uka-check-baseline/v1"):
    {"format": "...", "meta": {bin, model, n_tokens, temp, seed, uka_args,
                               forced_env, stripped_inherited_env, git_commit,
                               created_utc, prompts: {P: text}},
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
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import uka_strict_bench as sb  # noqa: E402  (sha256/parse_stats/prompts reuse)

BASELINE_FORMAT = "uka-check-baseline/v1"

# Tests that use the HIP runtime in their default mode. CPU_TEST_ARGS
# selects the host oracle for tests that can run in both tiers.
GPU_TESTS = {
    "uka-exl3-test",
    "uka-sample-test",
    "uka-gdn-verify-test",
    "uka-grouped-routed-moe-test",
    "uka-lmhead-test",
    "uka-treewy-gdn-test",
    "uka-tree-qsa-ple-test",
    "uka-tree-singlepass-test",
}

CPU_TEST_ARGS = {
    "uka-treewy-gdn-test": ("--cpu-only",),
    "uka-tree-qsa-ple-test": ("--cpu-only",),
}

CONFLICT_MARKER_RE = re.compile(rb"^(?:<{7}|>{7}|\|{7}|={7}(?=\s*$))")

SOURCE_SUFFIXES = {".cpp", ".c", ".cc", ".h", ".hpp", ".hip"}

# Standard env the gate pins on every generation run (overridable via
# --env K=V). BanditSpec is adaptive/timing-dependent when enabled, which
# would legitimately vary steps/accepted across reps; the strict
# determinism gate therefore measures the deterministic path by default.
STANDARD_GATE_ENV = {"UKA_BANDIT_SPEC": "0"}

# The canonical baseline: a fixed repo path, always read via
# `git show <base>:<path>` so a branch cannot smuggle in its own copy.
CANON_BASELINE = "uka-check-baseline/v1.json"

# --propose-baseline output: the only baseline artifact an agent may write.
PROPOSED_BASELINE = "uka-check-baseline/v1.proposed.json"

# Frozen hot-expert placement fixture (committed; the engine's default
# profile). Baselines bind to it (or to an explicit UKA_HOT_PROFILE path).
FROZEN_PROFILE = "uka-check-baseline/hot_profile.frozen"

_DEFAULT_ANCHOR = (Path(os.environ["XDG_CONFIG_HOME"]) / "uka" / "baseline-approved"
                   if os.environ.get("XDG_CONFIG_HOME")
                   else Path.home() / ".config" / "uka" / "baseline-approved")

# Human-owned approval anchor: sha256 of the approved v1.json bytes +
# approval time. It lives outside the repository by default; agents never
# create or modify it. UKA_BASELINE_ANCHOR overrides the path for tests.
ANCHOR_PATH = Path(os.environ.get("UKA_BASELINE_ANCHOR",
                                  str(_DEFAULT_ANCHOR)))

# Placement fingerprint emitted by engine stderr after weight upload:
#   [uka] hot placement fingerprint=<16 hex> (profile=<path>)
FINGERPRINT_RE = re.compile(rb"hot placement fingerprint=([0-9a-fA-F]{16})")
PROFILE_PATH_RE = re.compile(
    rb"hot placement fingerprint=[0-9a-fA-F]{16} \(profile=([^)]*)\)")

# Harness files extracted from <base> by --gate bootstrap mode.
GATE_SOURCES = ("scripts/uka_check.py", "scripts/uka_strict_bench.py")
BOOTSTRAP_DIR = ".gate-bootstrap"


def sha256_hex(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# --------------------------------------------------------------------------- #
# Repo helpers / hygiene
# --------------------------------------------------------------------------- #


def _git(repo: Path, *args: str) -> tuple[int, str]:
    try:
        p = subprocess.run(["git", "-C", str(repo), *args],
                           capture_output=True, text=True, timeout=60)
        return p.returncode, p.stdout + p.stderr
    except (OSError, subprocess.TimeoutExpired) as e:
        return 127, str(e)


def _git_show(repo: Path, spec: str) -> bytes | None:
    """`git show <spec>` as raw bytes (None on failure)."""
    try:
        p = subprocess.run(["git", "-C", str(repo), "show", spec],
                           capture_output=True, timeout=60)
        return p.stdout if p.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def self_bootstrap(repo: Path, base: str, argv: list[str]) -> int:
    """--gate: extract <base>'s copy of the harness and run it, so the
    branch under test cannot weaken the gate it is measured by."""
    d = repo / BOOTSTRAP_DIR
    d.mkdir(exist_ok=True)
    for rel in GATE_SOURCES:
        data = _git_show(repo, f"{base}:{rel}")
        if data is None:
            print(f"[gate] FAIL: cannot extract {base}:{rel} "
                  f"(gate sources must exist on {base})")
            return 1
        (d / Path(rel).name).write_bytes(data)
    args = list(argv)
    if not any(a == "--repo" or a.startswith("--repo=") for a in args):
        args += ["--repo", str(repo)]
    print(f"[gate] executing {base}:scripts/uka_check.py "
          f"(extracted to {d})")
    p = subprocess.run([sys.executable, str(d / "uka_check.py"), *args])
    return p.returncode


def git_head(repo: Path) -> str | None:
    rc, out = _git(repo, "rev-parse", "HEAD")
    return out.strip() if rc == 0 else None


def git_branch(repo: Path) -> str | None:
    rc, out = _git(repo, "rev-parse", "--abbrev-ref", "HEAD")
    name = out.strip() if rc == 0 else ""
    return name if name and name != "HEAD" else None


def merge_base(repo: Path, base: str) -> str | None:
    """merge-base(base, HEAD), falling back to base itself."""
    rc, mb = _git(repo, "merge-base", base, "HEAD")
    mb = mb.strip() if rc == 0 else ""
    if not mb:
        rc, mb = _git(repo, "rev-parse", "--verify", f"{base}^{{commit}}")
        mb = mb.strip() if rc == 0 else ""
    return mb or None


def changed_paths(repo: Path, base: str | None) -> list[str]:
    """All paths that differ from <base>: committed (merge-base...HEAD) +
    staged + unstaged + untracked (non-ignored). Empty when git fails."""
    paths: set[str] = set()
    if base:
        mb = merge_base(repo, base)
        if mb:
            rc, out = _git(repo, "diff", "--name-only", f"{mb}...HEAD")
            if rc == 0:
                paths.update(l for l in out.splitlines() if l.strip())
    for args in (("diff", "--name-only"), ("diff", "--name-only", "--cached")):
        rc, out = _git(repo, *args)
        if rc == 0:
            paths.update(l for l in out.splitlines() if l.strip())
    rc, out = _git(repo, "ls-files", "--others", "--exclude-standard")
    if rc == 0:
        paths.update(l for l in out.splitlines() if l.strip())
    return sorted(paths)


# paths that make the full (GPU) tier mandatory
CODE_PATH_PREFIXES = ("src/", "include/")
CODE_PATH_FILES = {"CMakeLists.txt"}

# paths whose change is never eligible for auto-merge (human review)
GATE_PATH_PATTERNS = (
    "scripts/uka_check.py", "scripts/test_uka_check_cpu.py",
    "scripts/uka_strict_bench.py", "scripts/test_strict_bench_cpu.py",
    "*.baseline.json", "*baseline*.json",
    "AGENTS.md", ".devin/*", "docs/MERGE_GATE*",
)


def check_tier(ran_tier: str, changed: list[str]) -> dict:
    trig = [f for f in changed
            if f in CODE_PATH_FILES
            or any(f.startswith(p) for p in CODE_PATH_PREFIXES)]
    required = "full" if trig else "cpu"
    ok = required == "cpu" or ran_tier == "full"
    detail = f"required={required} ran={ran_tier} changed={len(changed)}"
    if trig:
        detail += f" code-paths: {', '.join(trig[:8])}"
    return {"status": "PASS" if ok else "REQUIRES-FULL",
            "detail": detail, "required": required, "ran": ran_tier}


def check_gate_policy(changed: list[str]) -> dict:
    flagged = [f for f in changed
               if any(fnmatch.fnmatchcase(f, pat)
                      for pat in GATE_PATH_PATTERNS)]
    if flagged:
        return {"status": "HUMAN-REVIEW",
                "detail": "gate-sensitive files changed — never eligible "
                          "for auto-merge (human review mandatory): "
                          + ", ".join(flagged)}
    return {"status": "PASS", "detail": ""}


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


def check_diff_check(repo: Path, base: str | None) -> dict:
    """Worktree + staged + committed-vs-base whitespace/conflict hygiene."""
    rc1, out1 = _git(repo, "diff", "--check")
    rc2, out2 = _git(repo, "diff", "--cached", "--check")
    if rc1 == 127:
        return {"status": "SKIP", "detail": "git unavailable"}
    bad = []
    if rc1 != 0 or out1.strip():
        bad.append("git diff --check: " + out1.strip()[:300])
    if rc2 != 0 or out2.strip():
        bad.append("git diff --cached --check: " + out2.strip()[:300])
    base_info = "no --base"
    if base:
        # merge-base fallback order: merge-base(base, HEAD) -> base itself.
        # `git diff --check <mb>...HEAD` then covers committed dirty lines
        # on the branch even if <base> moved ahead.
        rc, mb = _git(repo, "merge-base", base, "HEAD")
        mb = mb.strip() if rc == 0 else ""
        if not mb:
            rc, mb = _git(repo, "rev-parse", "--verify", f"{base}^{{commit}}")
            mb = mb.strip() if rc == 0 else ""
        if not mb:
            bad.append(f"base ref {base!r} not found "
                       "(pass --base correctly or --base '' to disable)")
            base_info = "base missing"
        else:
            rc3, out3 = _git(repo, "diff", "--check", f"{mb}...HEAD")
            if rc3 != 0 or out3.strip():
                bad.append(f"git diff --check {base}...HEAD: "
                           + out3.strip()[:300])
            base_info = f"vs {base} (merge-base {mb[:8]})"
    if bad:
        return {"status": "FAIL", "detail": " | ".join(bad)}
    return {"status": "PASS", "detail": base_info}


# --------------------------------------------------------------------------- #
# Build freshness
# --------------------------------------------------------------------------- #


def check_build(build_dir: Path, repo: Path, *, no_build: bool,
                timeout: int, jobs: int,
                ninja: str | None = "auto") -> dict:
    """Ensure the build is current before tests/model runs use it."""
    if no_build:
        return {"status": "SKIP", "detail": "--no-build"}
    if ninja == "auto":
        ninja = shutil.which("ninja")
    if ninja:
        try:
            p = subprocess.run([ninja, "-C", str(build_dir), f"-j{jobs}"],
                               capture_output=True, text=True,
                               timeout=timeout or None)
        except subprocess.TimeoutExpired:
            return {"status": "FAIL",
                    "detail": f"ninja timed out after {timeout}s"}
        tail = (p.stdout + p.stderr).strip()[-300:]
        if p.returncode == 0:
            return {"status": "PASS",
                    "detail": f"ninja -j{jobs} clean ({tail.splitlines()[-1] if tail else 'no work'})"}
        return {"status": "FAIL",
                "detail": f"ninja rc={p.returncode}: {tail}"}
    # fallback: fail if any build/uka* binary is older than the HEAD sources
    bins = [p for p in build_dir.glob("uka*")
            if p.is_file() and os.access(p, os.X_OK)]
    if not bins:
        return {"status": "FAIL",
                "detail": f"no uka* binaries in {build_dir} "
                          "(and ninja unavailable)"}
    srcs = [f for f in repo_files(repo)
            if build_dir not in f.parents
            and (f.suffix in SOURCE_SUFFIXES or f.name == "CMakeLists.txt")]
    try:
        newest_src = max(f.stat().st_mtime for f in srcs)
    except (ValueError, OSError):
        newest_src = 0
    stale = sorted(b.name for b in bins
                   if b.stat().st_mtime < newest_src)
    if stale:
        return {"status": "FAIL",
                "detail": "stale build (ninja unavailable): "
                          + ", ".join(stale[:8]) + " older than sources"}
    return {"status": "PASS",
            "detail": f"{len(bins)} binaries fresh "
                      "(mtime check, ninja unavailable)"}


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


def run_test_binary(path: Path, args: tuple[str, ...], timeout: int, env: dict) -> dict:
    t0 = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix=f"{path.name}-", dir=path.parent) as cwd:
            test_env = {**env, "TMPDIR": cwd, "PYTHONDONTWRITEBYTECODE": "1"}
            p = subprocess.run([str(path), *args], cwd=cwd, env=test_env,
                               capture_output=True, timeout=timeout or None)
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
    """Return (check, per-test results), using host oracles in the CPU tier."""
    found = discover_test_binaries(build_dir.resolve())
    selected = select_tests(found, only)
    unknown = [p for p in (only or [])
               if not any(fnmatch.fnmatchcase(t.name, p) for t in found)]
    results: list[dict] = []
    skipped_gpu = []
    for t in selected:
        args = () if run_gpu else CPU_TEST_ARGS.get(t.name, ())
        if not run_gpu and t.name in GPU_TESTS and not args:
            skipped_gpu.append(t.name)
            results.append({"name": t.name, "status": "SKIP",
                            "detail": "needs GPU (HIP runtime)"})
        else:
            results.append(run_test_binary(t, args, timeout, env))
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
# Full tier: generation runs (determinism / spec-parity / parity)
# --------------------------------------------------------------------------- #


def stripped_env(forced: dict) -> tuple[dict, list[str]]:
    """Same env hygiene as uka_strict_bench: no UKA_* leaks into children."""
    stripped = sorted(k for k in os.environ if k.startswith("UKA_"))
    env = {k: v for k, v in os.environ.items() if not k.startswith("UKA_")}
    env.update(forced)
    env.pop("UKA_PROF", None)
    return env, stripped


def gen_cmd(args: argparse.Namespace, cfg_args: list[str],
            prompt: str) -> list[str]:
    return [args.bin, "--model", args.model,
            "--max-tokens", str(args.n_tokens),
            "--temp", str(args.temp), "--seed", str(args.seed)] \
        + cfg_args + ["--prompt", prompt]


def run_generation(args: argparse.Namespace, prompts: list[tuple[str, str]],
                   configs: dict[str, list[str]], env: dict,
                   runs_dir: Path) -> list[dict]:
    """--reps runs per (prompt, config); strict_bench-compatible records."""
    runs: list[dict] = []
    for pname, ptext in prompts:
        for cname, cargs in configs.items():
            for rep in range(args.reps):
                cmd = gen_cmd(args, cargs, ptext)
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
                stem = f"{sb.sanitize(cname)}__{sb.sanitize(pname)}__rep{rep}"
                (runs_dir / f"{stem}.stdout.txt").write_bytes(out_b)
                (runs_dir / f"{stem}.stderr.txt").write_bytes(err_b)
                m_fp = FINGERPRINT_RE.search(err_b)
                m_pp = PROFILE_PATH_RE.search(err_b)
                rec = {
                    "config": cname, "prompt": pname, "rep": rep, "rc": rc,
                    "timed_out": timed_out, "wall_s": round(wall, 3), "ok": ok,
                    "placement_fp": (m_fp.group(1).decode().lower()
                                     if m_fp else None),
                    "profile_path": (m_pp.group(1).decode("utf-8", "replace")
                                     if m_pp else None),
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
                tag = f"{cname} x {pname} rep{rep + 1}/{args.reps}"
                if ok:
                    spec = (f" spec={st['spec_tag']} steps={st['steps']}"
                            f" acc={st['accepted']}/{st['drafts']}"
                            if st["spec_tag"] else "")
                    print(f"[run] {tag}: {st['decode_tok']} tok "
                          f"sha={rec['gen_sha256'][:12]}{spec}", flush=True)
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
        s = ",".join(f"{r['config']}x{r['prompt']}/rep{r['rep']}:"
                     f"{r['decode_tok']}tok" for r in short)
        return {"status": "FAIL", "detail": f"early EOS: {s} < {n_tokens}"}
    return {"status": "PASS", "detail": ""}


def _spec_variance(rs: list[dict]) -> str:
    """min/max/mean of steps+accepted across reps (informational)."""
    spec = [r for r in rs if r["spec_tag"]]
    if not spec:
        return ""
    steps = [r["steps"] for r in spec]
    acc = [r["accepted"] for r in spec]
    return (f"steps {min(steps)}-{max(steps)} mean "
            f"{sum(steps) / len(steps):.1f}; "
            f"acc {min(acc)}-{max(acc)} mean {sum(acc) / len(acc):.1f}")


def check_determinism(runs: list[dict], reps: int,
                      bandit: bool = False) -> dict:
    """Strict: (gen sha256, steps, accepted) identical across reps.
    Bandit mode (UKA_BANDIT_SPEC=1): gen sha256 identical only —
    steps/accepted are logged as variance data, never gated."""
    if reps < 2:
        return {"status": "SKIP", "detail": "reps<2",
                "mode": "bandit" if bandit else "strict"}
    cells: dict[tuple[str, str], list[dict]] = {}
    for r in runs:
        cells.setdefault((r["config"], r["prompt"]), []).append(r)
    wobbles = []
    detail = []
    for (cname, pname), rs in sorted(cells.items()):
        rs = sorted(rs, key=lambda r: r["rep"])
        if bandit:
            sigs = {r["gen_sha256"] for r in rs}
        else:
            sigs = {(r["gen_sha256"], r["steps"], r["accepted"]) for r in rs}
        rep_s = " ".join(
            f"rep{r['rep']}[sha={r['gen_sha256'][:12]}"
            + (f" steps={r['steps']} acc={r['accepted']}"
               if r["spec_tag"] else "") + "]"
            for r in rs)
        var = _spec_variance(rs)
        cell_s = f"{cname}x{pname}: {rep_s}" + (f" ({var})" if var else "")
        detail.append(cell_s)
        if len(sigs) != 1:
            wobbles.append(f"{cname}x{pname}")
    mode = "bandit" if bandit else "strict"
    if wobbles:
        what = "text differs" if bandit else "sha/steps/accepted differ"
        return {"status": "NON-DETERMINISTIC",
                "detail": f"mode={mode} {what}: " + " | ".join(detail),
                "mode": mode}
    return {"status": "PASS",
            "detail": f"mode={mode} " + " | ".join(detail),
            "mode": mode}


def check_spec_parity(runs: list[dict], prompts: list[tuple[str, str]],
                      has_drafter_args: bool, mandatory: bool) -> dict:
    """rep-0 spec output must be bit-identical to rep-0 plain output."""
    if not has_drafter_args:
        if mandatory:
            return {"status": "FAIL",
                    "detail": "spec-parity is mandatory on --full: pass "
                              "--uka-args with the drafter flags (or gate "
                              "with --cpu only)"}
        return {"status": "SKIP",
                "detail": "no drafter args in --uka-args"}
    rep0 = {(r["config"], r["prompt"]): r for r in runs if r["rep"] == 0}
    diffs = []
    for pname, _ in prompts:
        spec = rep0.get(("spec", pname))
        plain = rep0.get(("plain", pname))
        if spec is None or plain is None or not spec["ok"] or not plain["ok"]:
            diffs.append(f"{pname}: missing/failed rep-0 run")
            continue
        if spec["gen_sha256"] == plain["gen_sha256"]:
            continue
        d = sb.first_diff(plain["gen_text"], spec["gen_text"])
        msg = (f"{pname}: spec sha {spec['gen_sha256'][:12]} != "
               f"plain {plain['gen_sha256'][:12]}")
        if d is not None:
            msg += (f" first diff byte {d} "
                    f"(len {len(plain['gen_text'])} vs "
                    f"{len(spec['gen_text'])})"
                    f" plain=...{sb.excerpt(plain['gen_text'], d)}..."
                    f" spec=...{sb.excerpt(spec['gen_text'], d)}...")
        diffs.append(msg)
    if diffs:
        return {"status": "FAIL", "detail": " | ".join(diffs)}
    return {"status": "PASS",
            "detail": f"{len(prompts)} prompt(s) bit-identical "
                      "with/without drafter"}


def baseline_meta(args: argparse.Namespace, prompts: list[tuple[str, str]],
                  forced_env: dict, stripped: list[str],
                  repo: Path, rep0: dict | None = None) -> dict:
    meta = {
        "bin": str(Path(args.bin).resolve()),
        "model": str(Path(args.model).resolve()),
        "n_tokens": args.n_tokens, "temp": str(args.temp),
        "seed": args.seed, "uka_args": shlex.split(args.uka_args),
        "target_args": shlex.split(args.target_args),
        "forced_env": forced_env,
        "stripped_inherited_env": stripped,
        "git_commit": git_head(repo),
        "git_branch": git_branch(repo),
        "human_approved": False,   # proposals are never human-approved;
                                   # approval lives in the anchor file
        "reason": args.reason or "",
        "created_utc": datetime.datetime.now(datetime.timezone.utc)
                        .strftime("%Y-%m-%dT%H:%M:%SZ"),
        "prompts": {p: t for p, t in prompts},
    }
    # Placement binding: record which profile ranked the hot/cold split,
    # its content hash, and the placement fingerprint the run emitted.
    r0 = rep0.get(prompts[0][0]) if rep0 and prompts else None
    prof = (r0 or {}).get("profile_path")
    meta["placement_fingerprint"] = (r0 or {}).get("placement_fp")
    meta["profile"] = str(Path(prof).resolve()) if prof else None
    meta["profile_sha256"] = None
    if prof:
        p = Path(prof)
        if not p.is_absolute():
            p = Path.cwd() / p
        if p.is_file():
            meta["profile_sha256"] = sha256_hex(p.read_bytes())
    return meta


META_COMPARE_FIELDS = ("model", "target_args", "uka_args", "n_tokens", "temp",
                       "seed", "forced_env", "stripped_inherited_env")


def check_baseline_meta(base_meta: dict, now_meta: dict) -> list[str]:
    """Human-readable mismatch list; empty means metadata agrees."""
    diffs = []
    for f in META_COMPARE_FIELDS:
        bv, nv = base_meta.get(f), now_meta.get(f)
        if bv != nv:
            bs, ns = str(bv), str(nv)
            diffs.append(f"{f}: baseline={bs[:80]!r} != now={ns[:80]!r}")
    return diffs


def baseline_doc(meta: dict, rep0: dict[str, dict]) -> dict:
    return {
        "format": BASELINE_FORMAT,
        "meta": meta,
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


def token_agreement(a: bytes, b: bytes) -> float:
    """Positional word-match ratio — a rough human-facing quality metric."""
    wa, wb = a.split(), b.split()
    if not wa and not wb:
        return 1.0
    m = sum(1 for x, y in zip(wa, wb) if x == y)
    return m / max(len(wa), len(wb), 1)


def quality_rows(rep0: dict[str, dict], prompts: list[tuple[str, str]],
                 base_results: dict) -> list[dict]:
    """Per-prompt stats a human reviews before approving a parity FAIL."""
    rows = []
    for pname, _ in prompts:
        r = rep0.get(pname)
        b = base_results.get(pname) or {}
        cand = r["gen_text"] if r else b""
        ref = b.get("gen_text", "").encode("utf-8")
        d = sb.first_diff(ref, cand)
        prefix = d if d is not None else min(len(ref), len(cand))
        rows.append({
            "prompt": pname,
            "match": bool(r and r["gen_sha256"] == b.get("gen_sha256")),
            "baseline_sha256": b.get("gen_sha256"),
            "candidate_sha256": r["gen_sha256"] if r else None,
            "first_diff_byte": d,
            "common_prefix_frac": round(prefix / max(len(ref), len(cand), 1), 4),
            "token_agreement": round(token_agreement(ref, cand), 4),
            "baseline_gen_bytes": len(ref), "candidate_gen_bytes": len(cand),
            "candidate_steps": r["steps"] if r else None,
            "candidate_accepted": r["accepted"] if r else None,
        })
    return rows


def compare_baseline_doc(rep0: dict[str, dict],
                         prompts: list[tuple[str, str]], doc: dict,
                         now_meta: dict, repo: Path, base_ref: str,
                         check_provenance: bool = True,
                         source: str = "") -> dict:
    """Compare rep-0 outputs vs a loaded baseline doc (meta + provenance
    + sha256). `source` is shown in PASS details."""
    base_meta = doc.get("meta") or {}
    meta_diffs = check_baseline_meta(base_meta, now_meta)
    if check_provenance:
        # provenance: baseline must be human-approved on the base line
        bc = base_meta.get("git_commit")
        if not bc:
            meta_diffs.append("git_commit: missing (re-record on "
                              f"{base_ref} via --propose-baseline + human "
                              "approve)")
        else:
            rc, _ = _git(repo, "merge-base", "--is-ancestor", bc, base_ref)
            if rc != 0:
                meta_diffs.append(
                    f"git_commit {bc[:8]} is not an ancestor of {base_ref}")
        br = base_meta.get("git_branch")
        if br != "main":
            meta_diffs.append(f"git_branch: baseline written on {br!r}, "
                              "expected 'main'")
    if meta_diffs:
        return {"status": "FAIL",
                "detail": "baseline meta/provenance mismatch: "
                          + "; ".join(meta_diffs[:6]),
                "quality": quality_rows(rep0, prompts, doc["results"])}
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
        meta_p = base_meta.get("prompts", {}).get(pname)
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
        return {"status": "FAIL", "detail": " | ".join(diffs),
                "quality": quality_rows(rep0, prompts, base)}
    return {"status": "PASS",
            "detail": f"{len(prompts)} prompt(s) bit-identical to {source}",
            "quality": quality_rows(rep0, prompts, base)}


def resolve_bound_profile(repo: Path,
                          meta: dict) -> tuple[Path | None, str, bool]:
    """The profile file the baseline binds runs to (UKA_HOT_PROFILE).
    Returns (path, detail, failed); path is None when the baseline recorded
    no profile file (vacuous binding — runs go unforced, matching record
    time) or for unbound baselines. failed=True only when a recorded
    profile sha256 cannot be reproduced — placement drift."""
    if not meta.get("placement_fingerprint"):
        return None, "baseline has no placement binding", False
    want_sha = meta.get("profile_sha256")
    p = meta.get("profile")
    if not p and want_sha is None:
        return None, "baseline bound to no profile file", False
    cands: list[Path] = []
    if p:
        pp = Path(p)
        cands.append(pp if pp.is_absolute() else repo / pp)
    cands.append(repo / FROZEN_PROFILE)
    seen: set[str] = set()
    tried: list[str] = []
    for c in cands:
        key = str(c)
        if key in seen:
            continue
        seen.add(key)
        if not c.is_file():
            tried.append(f"{c} (missing)")
            continue
        sha = sha256_hex(c.read_bytes())
        tried.append(f"{c} sha256={sha[:12]}")
        if want_sha is None or sha == want_sha:
            return c, f"bound {c}", False
    return None, ("recorded profile sha256 "
                  f"{str(want_sha)[:12] if want_sha else '?'} matches none of: "
                  + "; ".join(tried)), True


def approval_state(canon_raw: bytes | None) -> dict:
    """Anchor gate: parity is authoritative only when the human-owned
    anchor file's sha256 equals the committed baseline's exact bytes."""
    if canon_raw is None:
        return {"approved": False, "detail": "no baseline bytes"}
    try:
        anchor = json.loads(ANCHOR_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        return {"approved": False,
                "detail": f"no readable approval anchor {ANCHOR_PATH} ({e})"}
    want = anchor.get("sha256") if isinstance(anchor, dict) else None
    if not want:
        return {"approved": False,
                "detail": f"approval anchor {ANCHOR_PATH} lacks sha256 "
                          "(tampered?)"}
    got = sha256_hex(canon_raw)
    if got != want:
        return {"approved": False,
                "detail": f"baseline sha256 {got[:12]} != anchor "
                          f"{str(want)[:12]} ({ANCHOR_PATH})"}
    return {"approved": True,
            "detail": f"anchor-approved sha256 {got[:12]} "
                      f"({anchor.get('approved_utc', '?')})"}


def check_placement(base_meta: dict, rep0: dict[str, dict],
                    bind_err: str | None) -> dict | None:
    """Placement-drift gate: the run's hot-expert fingerprint must equal the
    baseline's. Returns a NOT_COMPARABLE check, or None when bound."""
    want_fp = base_meta.get("placement_fingerprint")
    if not want_fp:
        return {"status": "NOT_COMPARABLE",
                "detail": "baseline has no placement binding (profile/"
                          "fingerprint) — re-record via --propose-baseline"}
    if bind_err:
        return {"status": "NOT_COMPARABLE",
                "detail": f"placement profile drift: {bind_err}"}
    missing = sorted(p for p, r in rep0.items()
                     if not r.get("placement_fp"))
    if missing:
        return {"status": "NOT_COMPARABLE",
                "detail": "run(s) emitted no placement fingerprint: "
                          + ", ".join(missing)}
    drift = [f"{p}: fp {r['placement_fp']} != baseline {want_fp}"
             for p, r in sorted(rep0.items())
             if r["placement_fp"] != want_fp]
    if drift:
        return {"status": "NOT_COMPARABLE",
                "detail": "placement fingerprint drift: " + " | ".join(drift)}
    return None


def check_parity(rep0: dict[str, dict], prompts: list[tuple[str, str]],
                 canon_doc: dict | None, canon_raw: bytes | None,
                 proposed_path: Path | None,
                 now_meta: dict, repo: Path, base_ref: str,
                 bind_err: str | None, mandatory: bool) -> dict:
    """Parity vs THE CANONICAL baseline (git show <base>:<CANON_BASELINE>).
    Mandatory on --full — a missing canonical baseline is a FAIL, never a
    silent SKIP. Authoritative only when the approval anchor's sha256
    matches the baseline bytes; otherwise ADVISORY (WARN). Placement drift
    is NOT_COMPARABLE, never PASS/FAIL."""
    if proposed_path is not None:
        return {"status": "SKIP",
                "detail": f"baseline proposal -> {proposed_path} "
                          "(promote: scripts/uka_baseline_approve.py, "
                          "then commit v1.json on main)"}
    if canon_doc is None:
        if mandatory:
            return {"status": "FAIL",
                    "detail": f"no canonical baseline at "
                              f"{base_ref}:{CANON_BASELINE} — parity is "
                              "mandatory on --full; a human records one on "
                              "main via --propose-baseline + "
                              "scripts/uka_baseline_approve.py"}
        return {"status": "SKIP",
                "detail": f"no canonical baseline at {base_ref}:{CANON_BASELINE}"}
    appr = approval_state(canon_raw)
    placement = check_placement(canon_doc.get("meta") or {}, rep0, bind_err)
    if not appr["approved"]:
        r = compare_baseline_doc(rep0, prompts, canon_doc, now_meta,
                                 repo, base_ref, check_provenance=True,
                                 source=f"{base_ref}:{CANON_BASELINE}")
        note = ("" if placement is None
                else " | placement: " + placement["detail"][:200])
        return {"status": "WARN",
                "detail": f"baseline not anchor-approved "
                          f"({appr['detail']}) — advisory compare "
                          f"{r['status']}: {r['detail'][:300]}{note}",
                "approved": False}
    if placement is not None:
        placement["approved"] = True
        placement["detail"] += f" [{appr['detail']}]"
        return placement
    r = compare_baseline_doc(rep0, prompts, canon_doc, now_meta,
                             repo, base_ref, check_provenance=True,
                             source=f"{base_ref}:{CANON_BASELINE}")
    r["approved"] = True
    return r


def check_advisory_parity(rep0: dict[str, dict],
                          prompts: list[tuple[str, str]],
                          baseline_path: Path, now_meta: dict) -> dict:
    """Non-canonical --baseline: WARN-only, never affects the verdict."""
    doc = load_baseline(baseline_path)
    if doc is None:
        return {"status": "WARN",
                "detail": f"advisory baseline unreadable: {baseline_path}"}
    r = compare_baseline_doc(rep0, prompts, doc, now_meta, Path("."),
                             "main", check_provenance=False,
                             source=str(baseline_path))
    if r["status"] == "FAIL":
        return {"status": "WARN",
                "detail": "advisory compare FAIL (verdict unaffected): "
                          + r["detail"],
                "quality": r.get("quality")}
    return {"status": "PASS",
            "detail": f"advisory compare PASS vs {baseline_path}"}


# --------------------------------------------------------------------------- #
# Verdict
# --------------------------------------------------------------------------- #


def verdict(checks: dict[str, dict]) -> str:
    # WARN = advisory-only result (e.g. parity-advisory mismatch); never
    # affects the verdict. Everything else not PASS/SKIP fails the gate.
    return ("PASS" if all(c["status"] in ("PASS", "SKIP", "WARN")
                          for c in checks.values()) else "FAIL")


def emit_verdict(tier: str, checks: dict[str, dict], extra: dict) -> int:
    v = verdict(checks)
    per_check = " ".join(f"{k}={c['status']}" for k, c in checks.items())
    print()
    print(f"UKA-CHECK: {v} tier={tier} {per_check}")
    print("UKA-CHECK-JSON: " + json.dumps(
        {"verdict": v, "tier": tier,
         "checks": {k: {kk: vv for kk, vv in c.items()
                        if kk in ("status", "detail", "mode", "approved")}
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
                      help="CPU-only gate: build + hygiene + CPU test binaries")
    tier.add_argument("--full", action="store_true",
                      help="full gate: --cpu + GPU tests + model gates")
    ap.add_argument("--repo", default=".", help="repo/worktree root")
    ap.add_argument("--build-dir", default=None,
                    help="default <repo>/build")
    ap.add_argument("--no-build", action="store_true",
                    help="skip the ninja freshness check entirely")
    ap.add_argument("--jobs", type=int, default=2,
                    help="ninja parallelism for the freshness build (default 2)")
    ap.add_argument("--build-timeout", type=int, default=1800,
                    help="ninja timeout seconds (0 = none)")
    ap.add_argument("--base", default="main",
                    help="base ref for committed-diff hygiene (default main; "
                         "compared via merge-base)")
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
    ap.add_argument("--target-args", default="",
                    help="uka arguments shared by spec and plain (e.g. EXL3 and KV flags)")
    ap.add_argument("--uka-args", default="",
                    help="drafter arguments omitted from the plain spec-parity run")
    ap.add_argument("--env", action="append", default=[], metavar="K=V",
                    help="env forced onto every uka run (repeatable) — "
                         "inherited UKA_* is stripped; needed config must be "
                         "passed here, e.g. --env UKA_PIN_CHUNKS=4")
    ap.add_argument("--baseline", default=None, metavar="FILE",
                    help="NON-canonical baseline JSON — refused unless "
                         "--advisory-baseline is also passed (verdict-"
                         "unaffected WARN-only compare)")
    ap.add_argument("--advisory-baseline", action="store_true",
                    help="mark --baseline FILE as advisory (WARN-only)")
    ap.add_argument("--propose-baseline", action="store_true",
                    help=f"record rep-0 outputs into {PROPOSED_BASELINE} "
                         f"(never {CANON_BASELINE}); a human promotes it on "
                         "a host terminal with "
                         "scripts/uka_baseline_approve.py")
    ap.add_argument("--reason", default="",
                    help="reason recorded in the proposal's baseline meta")
    ap.add_argument("--quality-report", action="store_true",
                    help="write <out>/quality_report.json (per-prompt token "
                         "agreement / first-diff stats) for human review of "
                         "a parity FAIL — the approval escape path, never "
                         "an automatic re-baseline")
    ap.add_argument("--run-timeout", type=int, default=0,
                    help="per-run timeout seconds (0 = none)")
    ap.add_argument("--out", default="uka_check_out",
                    help="artifact dir (runs.jsonl, runs/, summary.json)")
    ap.add_argument("--gate", action="store_true",
                    help="bootstrap mode: extract and run <base>'s copy of "
                         "this harness from <repo>/.gate-bootstrap/ — the "
                         "only valid gate invocation")
    args = ap.parse_args(argv)

    if args.gate:
        return self_bootstrap(Path(args.repo).resolve(),
                              args.base or "main",
                              [a for a in (argv or sys.argv[1:])
                               if a != "--gate"])

    repo = Path(args.repo).resolve()
    build_dir = Path(args.build_dir).resolve() if args.build_dir \
        else repo / "build"
    args.bin = str(Path(args.bin).resolve()) if args.bin \
        else str(build_dir / "uka")

    checks: dict[str, dict] = {}
    extra: dict = {"build_dir": str(build_dir), "repo": str(repo)}

    # ---- build freshness -------------------------------------------------- #
    checks["build"] = check_build(build_dir, repo, no_build=args.no_build,
                                  timeout=args.build_timeout, jobs=args.jobs)
    print(f"[build] {checks['build']['status']} "
          f"{checks['build']['detail']}")

    # ---- hygiene ---------------------------------------------------------- #
    checks["conflict-markers"] = check_conflict_markers(repo)
    checks["diff-check"] = check_diff_check(repo, args.base)
    print(f"[hygiene] conflict-markers: {checks['conflict-markers']['status']} "
          f"{checks['conflict-markers']['detail']}")
    print(f"[hygiene] diff-check: {checks['diff-check']['status']} "
          f"{checks['diff-check']['detail']}")

    # ---- policy: required tier + gate-sensitive files -------------------- #
    changed = changed_paths(repo, args.base)
    checks["tier"] = check_tier("full" if args.full else "cpu", changed)
    checks["gate-policy"] = check_gate_policy(changed)
    print(f"[policy] tier: {checks['tier']['status']} "
          f"{checks['tier']['detail']}")
    print(f"[policy] gate-policy: {checks['gate-policy']['status']} "
          f"{checks['gate-policy']['detail']}")
    extra["changed_paths"] = changed

    child_env, _ = stripped_env({})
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

    # canonical baseline: always read from <base>'s committed copy — needed
    # BEFORE the generation runs so the bound placement profile can be
    # forced into every child env.
    canon_raw = _git_show(repo, f"{args.base}:{CANON_BASELINE}")
    canon_doc = None
    canon_err = None
    if canon_raw is not None:
        try:
            cand = json.loads(canon_raw.decode("utf-8"))
            if cand.get("format") == BASELINE_FORMAT and isinstance(
                    cand.get("results"), dict):
                canon_doc = cand
            else:
                canon_err = f"{args.base}:{CANON_BASELINE} is not " \
                            f"{BASELINE_FORMAT}"
        except json.JSONDecodeError:
            canon_err = f"{args.base}:{CANON_BASELINE} is not valid JSON"

    # Placement binding: force the baseline's profile onto every run so a
    # shared-mutable profile file can never silently rerank the hot set.
    canon_meta = (canon_doc or {}).get("meta") or {}
    bound_profile, bound_detail, bind_failed = \
        resolve_bound_profile(repo, canon_meta)
    bind_err = None
    if bound_profile is not None:
        print(f"[parity] UKA_HOT_PROFILE={bound_profile} ({bound_detail})")
    elif bind_failed:
        bind_err = bound_detail
        print(f"[parity] placement binding failed: {bind_err}")

    # standard gate env first (bandit OFF — deterministic path); explicit
    # --env overrides it (e.g. --env UKA_BANDIT_SPEC=1 -> bandit mode)
    forced_env = dict(STANDARD_GATE_ENV)
    for kv in args.env:
        if "=" not in kv:
            ap.error(f"--env expects K=V, got {kv!r}")
        k, v = kv.split("=", 1)
        forced_env[k] = v
    if "UKA_PROF" in forced_env:
        ap.error("UKA_PROF may not be forced on for the gate")
    gen_env, stripped = stripped_env(forced_env)
    if bound_profile is not None:
        # Not part of recorded forced_env — the binding is captured by
        # meta.profile / profile_sha256 / placement_fingerprint instead.
        gen_env["UKA_HOT_PROFILE"] = str(bound_profile)
    extra["stripped_inherited_env"] = stripped
    extra["forced_env"] = forced_env
    extra["bound_profile"] = str(bound_profile) if bound_profile else None

    # "spec" = the config under test (--uka-args drafter flags);
    # "plain" = same prompts without them (lossless-spec reference).
    target_args = shlex.split(args.target_args)
    spec_args = shlex.split(args.uka_args)
    configs: dict[str, list[str]] = {"spec": target_args + spec_args}
    if spec_args:
        configs["plain"] = target_args

    out_dir = Path(args.out)
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    runs = run_generation(args, prompts, configs, gen_env, runs_dir)
    with open(out_dir / "runs.jsonl", "w", encoding="utf-8") as f:
        for r in runs:
            f.write(json.dumps({k: v for k, v in r.items()
                                if k != "gen_text"},
                               ensure_ascii=False) + "\n")

    checks["runs"] = check_validity(runs, args.n_tokens)
    ok_runs = [r for r in runs if r["ok"]]
    bandit_active = forced_env.get("UKA_BANDIT_SPEC") == "1"
    det_key = "determinism-bandit" if bandit_active else "determinism"
    checks[det_key] = check_determinism(ok_runs, args.reps,
                                      bandit=bandit_active)
    checks["spec-parity"] = check_spec_parity(
        ok_runs, prompts, has_drafter_args=bool(spec_args),
        mandatory=True)

    rep0 = {r["prompt"]: r for r in runs
            if r["rep"] == 0 and r["config"] == "spec"}
    now_meta = baseline_meta(args, prompts, forced_env, stripped, repo, rep0)

    # agents may only PROPOSE a baseline — the proposal is immutable (never
    # v1.json) and only a human promotes it via uka_baseline_approve.py
    proposed = None
    if args.propose_baseline:
        proposed = repo / PROPOSED_BASELINE
        proposed.parent.mkdir(parents=True, exist_ok=True)
        doc = baseline_doc(now_meta, rep0)
        proposed.write_text(
            json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")
        print(f"[baseline] proposal -> {proposed} ({len(rep0)} prompt "
              f"entries; human_approved=false — promote with "
              f"scripts/uka_baseline_approve.py)")
    if canon_err:
        checks["parity"] = {"status": "FAIL",
                            "detail": f"corrupt canonical baseline: {canon_err}"}
    else:
        checks["parity"] = check_parity(
            rep0, prompts, canon_doc, canon_raw, proposed, now_meta, repo,
            args.base, bind_err, mandatory=True)

    if args.baseline:
        if not args.advisory_baseline:
            checks["parity-advisory"] = {
                "status": "FAIL",
                "detail": f"non-canonical baseline {args.baseline} refused: "
                          f"parity compares only {args.base}:{CANON_BASELINE}; "
                          "pass --advisory-baseline to use a local file as "
                          "WARN-only advisory"}
        else:
            checks["parity-advisory"] = check_advisory_parity(
                rep0, prompts, Path(args.baseline), now_meta)

    if args.quality_report and checks["parity"].get("quality"):
        qr = {"baseline": f"{args.base}:{CANON_BASELINE}", "meta": now_meta,
              "verdict": checks["parity"]["status"],
              "prompts": checks["parity"]["quality"],
              "note": "human review only — a parity FAIL must be approved "
                      "by a person before a new baseline is recorded on "
                      "main; never silently re-baseline"}
        qpath = out_dir / "quality_report.json"
        qpath.write_text(json.dumps(qr, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
        checks["parity"]["detail"] += f" | quality report: {qpath}"
        print(f"[quality] wrote {qpath}")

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
