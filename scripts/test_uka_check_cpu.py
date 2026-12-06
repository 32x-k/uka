#!/usr/bin/env python3
"""CPU tests for scripts/uka_check.py — fixture files only, no model/GPU.

Standard library only. Scenarios:

  1. discovery   build/uka-*-test glob, executable filter, --only matching,
                 GPU_TESTS classification (SKIP in --cpu, run in --full)
  2. build       ninja freshness check (clean/fail/--no-build SKIP) and the
                 mtime fallback when ninja is unavailable
  3. cpu-fail    one failing test stub -> rc 1, tests=FAIL
  4. hygiene     conflict marker -> FAIL; uncommitted trailing whitespace
                 -> FAIL; COMMITTED trailing whitespace on the branch is
                 caught by `git diff --check <merge-base>...HEAD`; unknown
                 --base -> FAIL
  5. baseline    canonical baseline is uka-check-baseline/v1.json committed
                 on main and read via `git show`; --propose-baseline writes
                 ONLY uka-check-baseline/v1.proposed.json (never v1.json,
                 always human_approved:false); missing canonical baseline
                 -> parity FAIL (mandatory on --full); meta/provenance/sha
                 mismatches -> FAIL; --baseline <other> is refused unless
                 --advisory-baseline -> WARN-only. Parity is authoritative
                 only when the approval anchor's sha256 equals the
                 committed baseline bytes; otherwise ADVISORY WARN
  6. determinism UKA_MOCK_NONDET (steps/accepted wobble per rep, spec
                 active via --uka-args --dflash2) -> NON-DETERMINISTIC, rc 1
  7. spec-parity plain vs drafter runs bit-identical -> PASS; a spec-only
                 mutation (UKA_MOCK_SPEC_MUT) -> FAIL; no --uka-args on
                 --full -> FAIL (mandatory, not SKIP)
  8. tier        required tier is derived from the diff: src//include//
                 CMakeLists.txt changes -> --cpu verdicts REQUIRES-FULL;
                 docs/scripts-only -> cpu OK; --full always satisfies;
                 uncommitted src edits also require full
  9. gate-policy a diff touching the harness, *baseline*.json or rule docs
                 -> HUMAN-REVIEW (verdict FAIL, never auto-mergeable)
 10. bandit      UKA_BANDIT_SPEC=0 is pinned in forced env (baseline meta);
                 with --env UKA_BANDIT_SPEC=1 the check row becomes
                 determinism-bandit: identical text + wobbling steps ->
                 PASS w/ variance logged; differing text -> FAIL
 11. bootstrap   --gate extracts main:scripts/uka_check.py (+strict_bench)
                 into <repo>/.gate-bootstrap/ and runs THAT copy — a
                 tampered worktree copy never runs; missing gate sources
                 on <base> -> FAIL
 12. placement   baseline meta binds the hot-expert profile (path, sha256,
                 fingerprint); runs are forced to UKA_HOT_PROFILE=<bound>;
                 fingerprint or profile-content drift -> NOT_COMPARABLE,
                 never PASS/FAIL
 13. anchor      approval anchor missing / sha-mismatch / tampered ->
                 parity WARN (verdict-unaffected advisory); matching anchor
                 -> authoritative PASS/FAIL; post-approval baseline byte
                 change -> WARN
 14. approve     scripts/uka_baseline_approve.py refuses non-TTY and
                 AGENT_ENV/T3_AGENT_SANDBOX_PROFILE; under a pty it
                 promotes proposed->v1.json atomically and writes the
                 anchor with sha256(v1.json)

The mock uka binary is reused verbatim from test_strict_bench_cpu.py
(UKA_MOCK_SPEC_MUT mutates output only when spec flags are in argv).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import uka_check  # noqa: E402
from test_strict_bench_cpu import MOCK_UKA  # noqa: E402

PASS_COUNT = 0
FAIL_COUNT = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS_COUNT, FAIL_COUNT
    if cond:
        PASS_COUNT += 1
        print(f"  PASS {name}")
    else:
        FAIL_COUNT += 1
        print(f"  FAIL {name}  {detail}")


def make_stub(path: Path, rc: int = 0, msg: str = "ok") -> Path:
    path.write_text(
        f"#!/usr/bin/env python3\nimport sys\n"
        f"print({msg!r})\nsys.exit({rc})\n", encoding="utf-8")
    path.chmod(0o755)
    return path


BUILD_NINJA_OK = "rule ok\n  command = true\nbuild stamp: ok\n"
BUILD_NINJA_FAIL = "rule fail\n  command = false\nbuild stamp: fail\n"


def make_build(tmp: Path, stubs: dict[str, int] | None = None,
               ninja: str = BUILD_NINJA_OK) -> Path:
    """Fixture build dir: valid build.ninja + uka-*-test stub binaries."""
    b = tmp / "build"
    b.mkdir(exist_ok=True)
    (b / "build.ninja").write_text(ninja, encoding="utf-8")
    for name, rc in (stubs or {"uka-ok-test": 0}).items():
        make_stub(b / name, rc=rc)
    return b


def make_mock(tmp: Path) -> Path:
    mock = tmp / "uka_mock"
    mock.write_text(MOCK_UKA, encoding="utf-8")
    mock.chmod(0o755)
    return mock


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args],
                   check=True, capture_output=True)


def make_repo(tmp: Path, name: str = "repo") -> Path:
    """A tiny committed git repo (branch `main`) for the hygiene checks."""
    repo = tmp / name
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    (repo / ".gitignore").write_text(
        ".gate-bootstrap/\nuka_check_out/\n.uka-baseline-approved\n"
        "uka-check-baseline/v1.proposed.json\n", encoding="utf-8")
    (repo / "hello.txt").write_text("hello\n", encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "-c", "user.email=t@t", "-c", "user.name=t",
        "commit", "-qm", "init")
    return repo


def run_gate(*argv: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPTS / "uka_check.py"),
                           *argv], capture_output=True, text=True)


# --- approval-anchor helpers ------------------------------------------------ #
# Every gate subprocess sees UKA_BASELINE_ANCHOR (set once in main()); it is
# a UKA_* var so uka_check strips it from generation children — which also
# means it lands in meta.stripped_inherited_env consistently for all tests.


def anchor_path() -> Path:
    return Path(os.environ["UKA_BASELINE_ANCHOR"])


def write_anchor_for(canon_bytes: bytes | None) -> None:
    """Simulate the human-owned anchor file (or remove it when None)."""
    p = anchor_path()
    if canon_bytes is None:
        if p.exists():
            p.unlink()
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({
        "baseline": "uka-check-baseline/v1.json",
        "sha256": hashlib.sha256(canon_bytes).hexdigest(),
        "approved_utc": "2026-01-01T00:00:00Z"}), encoding="utf-8")


def approve_proposal(repo: Path) -> None:
    """What scripts/uka_baseline_approve.py does on a host TTY:
    atomically promote v1.proposed.json -> v1.json and anchor its sha256."""
    proposed = repo / "uka-check-baseline" / "v1.proposed.json"
    canon = repo / "uka-check-baseline" / "v1.json"
    assert proposed.exists(), "no proposal to approve"
    canon.write_bytes(proposed.read_bytes())
    proposed.unlink()
    write_anchor_for(canon.read_bytes())


def verdict_json(out: str) -> dict | None:
    for line in out.splitlines():
        if line.startswith("UKA-CHECK-JSON: "):
            return json.loads(line[len("UKA-CHECK-JSON: "):])
    return None


def test_discovery(tmp: Path) -> None:
    print("== test 1: test-binary discovery, --only, GPU classification ==")
    b = make_build(tmp, {})
    make_stub(b / "uka-bandit-test")
    make_stub(b / "uka-suffix-test")
    make_stub(b / "uka-sample-test")          # GPU_TESTS member
    (b / "uka-broken-test").write_text("not executable\n")   # no +x
    make_stub(b / "uka")                                  # not a *-test
    found = [p.name for p in uka_check.discover_test_binaries(b)]
    check("discovers executable uka-*-test only",
          found == ["uka-bandit-test", "uka-ok-test", "uka-sample-test",
                    "uka-suffix-test"], str(found))
    sel = [p.name for p in uka_check.select_tests(
        uka_check.discover_test_binaries(b), ["uka-bandit-test"])]
    check("--only exact name", sel == ["uka-bandit-test"], str(sel))
    sel = [p.name for p in uka_check.select_tests(
        uka_check.discover_test_binaries(b), ["uka-s*"])]
    check("--only glob", sel == ["uka-sample-test", "uka-suffix-test"], str(sel))

    make_stub(b / "uka-grouped-routed-moe-test", rc=99)
    tree_tests = ("uka-treewy-gdn-test", "uka-tree-qsa-ple-test")
    for name in tree_tests:
        stub = b / name
        stub.write_text("#!/bin/sh\ntouch oracle-fixture\ntest \"$1\" = --cpu-only\n")
        stub.chmod(0o755)

    repo = make_repo(tmp)
    p = run_gate("--cpu", "--repo", str(repo), "--build-dir", str(b))
    v = verdict_json(p.stdout)
    check("rc==0", p.returncode == 0, f"rc={p.returncode}\n{p.stdout[-500:]}")
    check("verdict PASS", v and v["verdict"] == "PASS", str(v))
    check("build check PASS", v["checks"]["build"]["status"] == "PASS", str(v))
    tr = {r["name"]: r["status"] for r in v["test_results"]}
    check("GPU-only tests SKIP in --cpu",
          tr.get("uka-sample-test") == "SKIP"
          and tr.get("uka-grouped-routed-moe-test") == "SKIP", str(tr))
    check("both tree tests run their CPU oracle",
          all(tr.get(name) == "PASS" for name in tree_tests), str(tr))
    check("oracle fixture directories cleaned up",
          not any(any(b.glob(f"{name}-*")) for name in tree_tests))
    check("cpu tests PASS",
          tr.get("uka-bandit-test") == "PASS"
          and tr.get("uka-suffix-test") == "PASS", str(tr))

    p2 = run_gate("--cpu", "--repo", str(repo), "--build-dir", str(b),
                  "--only", "uka-sample-test")
    v2 = verdict_json(p2.stdout)
    check("--only gpu-test under --cpu -> FAIL",
          p2.returncode == 1 and v2["checks"]["tests"]["status"] == "FAIL",
          f"rc={p2.returncode} {v2}")

    p3 = run_gate("--cpu", "--repo", str(repo), "--build-dir", str(tmp / "nope"),
                  "--no-build")
    v3 = verdict_json(p3.stdout)
    check("missing build dir -> tests FAIL",
          p3.returncode == 1 and v3["checks"]["tests"]["status"] == "FAIL")


def test_build_check(tmp: Path) -> None:
    print("== test 2: build freshness (ninja / --no-build / mtime) ==")
    tmp = tmp / "t2"
    tmp.mkdir()
    repo = make_repo(tmp)

    b = make_build(tmp, ninja=BUILD_NINJA_FAIL)
    p = run_gate("--cpu", "--repo", str(repo), "--build-dir", str(b))
    v = verdict_json(p.stdout)
    check("ninja rc!=0 -> build FAIL",
          p.returncode == 1 and v["checks"]["build"]["status"] == "FAIL",
          f"rc={p.returncode} {v}")

    (tmp / "b2").mkdir()
    b2 = make_build(tmp / "b2", ninja=BUILD_NINJA_OK)
    p2 = run_gate("--cpu", "--repo", str(repo), "--build-dir", str(b2),
                  "--no-build")
    v2 = verdict_json(p2.stdout)
    check("--no-build -> build SKIP",
          p2.returncode == 0 and v2["checks"]["build"]["status"] == "SKIP",
          f"rc={p2.returncode} {v2}")

    # mtime fallback: stale binary vs newer source
    b3 = tmp / "b3" / "build"
    b3.mkdir(parents=True)
    binp = make_stub(b3 / "uka-ok-test")
    src = repo / "new_src.cpp"
    src.write_text("int x;\n", encoding="utf-8")
    os.utime(binp, (0, 0))          # binary older than any source
    r = uka_check.check_build(b3, repo, no_build=False, timeout=0, jobs=2,
                              ninja=None)
    check("stale mtime -> FAIL", r["status"] == "FAIL"
          and "stale" in r["detail"], str(r))
    os.utime(binp, None)            # fresh
    r2 = uka_check.check_build(b3, repo, no_build=False, timeout=0, jobs=2,
                               ninja=None)
    check("fresh mtime -> PASS", r2["status"] == "PASS", str(r2))
    r3 = uka_check.check_build(tmp / "empty-b", repo, no_build=False,
                               timeout=0, jobs=2, ninja=None)
    check("no binaries -> FAIL", r3["status"] == "FAIL", str(r3))


def test_cpu_fail(tmp: Path) -> None:
    print("== test 3: failing test stub fails the gate ==")
    tmp = tmp / "t3"
    tmp.mkdir()
    b = make_build(tmp, {"uka-ok-test": 0, "uka-bad-test": 3})
    repo = make_repo(tmp)
    p = run_gate("--cpu", "--repo", str(repo), "--build-dir", str(b))
    v = verdict_json(p.stdout)
    check("rc==1", p.returncode == 1, f"rc={p.returncode}")
    check("tests FAIL names uka-bad-test",
          v and "uka-bad-test" in v["checks"]["tests"]["detail"], str(v))
    check("verdict line present", "UKA-CHECK: FAIL" in p.stdout)


def test_hygiene(tmp: Path) -> None:
    print("== test 4: hygiene checks (worktree + committed vs base) ==")
    tmp = tmp / "t4"
    tmp.mkdir()
    b = make_build(tmp)
    repo = make_repo(tmp)
    (repo / "conflict.txt").write_text(
        "a\n<<<<<<< HEAD\nx\n=======\ny\n>>>>>>> branch\n", encoding="utf-8")
    p = run_gate("--cpu", "--repo", str(repo), "--build-dir", str(b))
    v = verdict_json(p.stdout)
    check("conflict marker -> FAIL", p.returncode == 1 and
          v["checks"]["conflict-markers"]["status"] == "FAIL",
          f"rc={p.returncode} {v}")
    (repo / "conflict.txt").unlink()

    (repo / "hello.txt").write_text("hello  \n", encoding="utf-8")  # trailing ws
    p2 = run_gate("--cpu", "--repo", str(repo), "--build-dir", str(b))
    v2 = verdict_json(p2.stdout)
    check("uncommitted trailing ws -> diff-check FAIL",
          p2.returncode == 1
          and v2["checks"]["diff-check"]["status"] == "FAIL",
          f"rc={p2.returncode} {v2}")
    git(repo, "checkout", "--", "hello.txt")

    # committed dirty line on the branch: worktree clean, but
    # `git diff --check main...HEAD` must catch it
    git(repo, "checkout", "-qb", "feat")
    (repo / "dirty.cpp").write_text("int x;  \n", encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "-c", "user.email=t@t", "-c", "user.name=t",
        "commit", "-qm", "dirty")
    p3 = run_gate("--cpu", "--repo", str(repo), "--build-dir", str(b))
    v3 = verdict_json(p3.stdout)
    check("committed trailing ws -> diff-check FAIL",
          p3.returncode == 1
          and v3["checks"]["diff-check"]["status"] == "FAIL",
          f"rc={p3.returncode} {v3}")
    check("base diff named in detail",
          "...HEAD" in v3["checks"]["diff-check"]["detail"], str(v3))

    # clean branch -> PASS with merge-base info
    git(repo, "checkout", "-q", "main")
    git(repo, "checkout", "-qb", "feat2")
    (repo / "clean.cpp").write_text("int y;\n", encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "-c", "user.email=t@t", "-c", "user.name=t",
        "commit", "-qm", "clean")
    p4 = run_gate("--cpu", "--repo", str(repo), "--build-dir", str(b))
    v4 = verdict_json(p4.stdout)
    check("clean branch -> diff-check PASS",
          p4.returncode == 0
          and v4["checks"]["diff-check"]["status"] == "PASS",
          f"rc={p4.returncode} {v4}")
    check("merge-base recorded in detail",
          "merge-base" in v4["checks"]["diff-check"]["detail"], str(v4))

    p5 = run_gate("--cpu", "--repo", str(repo), "--build-dir", str(b),
                  "--base", "no-such-ref")
    v5 = verdict_json(p5.stdout)
    check("unknown --base -> FAIL",
          p5.returncode == 1
          and v5["checks"]["diff-check"]["status"] == "FAIL",
          f"rc={p5.returncode} {v5}")


def run_full(tmp: Path, repo: Path, build: Path, mock: Path,
             *extra: str) -> subprocess.CompletedProcess:
    return run_gate("--full", "--repo", str(repo), "--build-dir", str(build),
                    "--bin", str(mock), "--model", "/fake/model",
                    "--out", str(tmp / "out"), *extra)


def commit_canon(repo: Path, doc_text: str | None = None,
                 anchor: bool = True) -> Path:
    """Commit the canonical baseline file on main (doc_text=None keeps the
    worktree copy). anchor=True also re-points the test anchor at the
    committed bytes — what uka_baseline_approve.py + a commit produce."""
    canon = repo / "uka-check-baseline" / "v1.json"
    if doc_text is not None:
        canon.parent.mkdir(parents=True, exist_ok=True)
        canon.write_text(doc_text, encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "-c", "user.email=t@t", "-c", "user.name=t",
        "commit", "-qm", "baseline")
    if anchor:
        write_anchor_for(canon.read_bytes())
    return canon


def test_baseline(tmp: Path) -> None:
    print("== test 5: canonical baseline / propose / advisory / mandatory ==")
    tmp = tmp / "t5"
    tmp.mkdir()
    b = make_build(tmp)
    repo = make_repo(tmp)
    mock = make_mock(tmp)
    canon = repo / "uka-check-baseline" / "v1.json"
    proposed = repo / "uka-check-baseline" / "v1.proposed.json"
    spec = ("--uka-args", "--dflash2 /fake/dflash2")

    # on --full, parity + spec-parity are MANDATORY: no canonical baseline
    # and no --uka-args -> FAIL, not SKIP
    p0 = run_full(tmp, repo, b, mock,
                  "--prompts", "P1", "--n-tokens", "192", "--reps", "1")
    v0 = verdict_json(p0.stdout)
    check("no canonical baseline -> parity FAIL (not SKIP)",
          v0["checks"]["parity"]["status"] == "FAIL"
          and "canonical baseline" in v0["checks"]["parity"]["detail"],
          str(v0["checks"]["parity"]))
    check("no --uka-args -> spec-parity FAIL (not SKIP)",
          v0["checks"]["spec-parity"]["status"] == "FAIL"
          and "mandatory" in v0["checks"]["spec-parity"]["detail"],
          str(v0["checks"]["spec-parity"]))

    # the old self-approval flags are gone entirely
    p0b = run_full(tmp, repo, b, mock,
                   "--write-baseline", str(canon),
                   "--i-am-human", "--reason", "nope",
                   *spec, "--prompts", "P1", "--n-tokens", "192", "--reps", "1")
    check("--write-baseline/--i-am-human removed (argparse rc=2)",
          p0b.returncode == 2
          and "unrecognized arguments" in p0b.stderr,
          f"rc={p0b.returncode} err={p0b.stderr[-200:]}")
    check("removed flags wrote nothing",
          not canon.exists() and not proposed.exists())

    # --propose-baseline: writes ONLY v1.proposed.json, human_approved:false
    (tmp / "out").rename(tmp / "out0d")
    p = run_full(tmp, repo, b, mock,
                 "--propose-baseline", "--reason", "fp32 reorder approved",
                 *spec,
                 "--prompts", "P1", "P2", "--n-tokens", "192", "--reps", "2")
    v = verdict_json(p.stdout)
    check("propose wrote v1.proposed.json", proposed.exists(),
          f"rc={p.returncode}\n{p.stdout[-600:]}\n{p.stderr[-300:]}")
    check("propose did NOT touch v1.json", not canon.exists())
    doc = json.loads(proposed.read_text(encoding="utf-8"))
    check("baseline format", doc["format"] == "uka-check-baseline/v1")
    check("baseline has P1+P2 sha256",
          doc["results"]["P1"]["gen_sha256"]
          and doc["results"]["P2"]["gen_sha256"])
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    check("git_commit recorded",
          doc["meta"].get("git_commit") == head, str(doc["meta"]))
    check("git_branch + reason + never-approved recorded",
          doc["meta"].get("git_branch") == "main"
          and doc["meta"].get("reason") == "fp32 reorder approved"
          and doc["meta"].get("human_approved") is False, str(doc["meta"]))
    check("bandit pinned off in meta forced_env",
          doc["meta"]["forced_env"].get("UKA_BANDIT_SPEC") == "0",
          str(doc["meta"]["forced_env"]))
    check("meta has bin/model/env fields",
          all(k in doc["meta"] for k in
              ("bin", "model", "uka_args", "forced_env",
               "stripped_inherited_env", "n_tokens", "temp", "seed")))
    check("meta records placement binding",
          all(k in doc["meta"] for k in
              ("profile", "profile_sha256", "placement_fingerprint"))
          and doc["meta"]["placement_fingerprint"], str(doc["meta"]))
    check("propose mode parity SKIP",
          v and v["checks"]["parity"]["status"] == "SKIP", str(v))

    # a second proposal still never touches v1.json
    canon.write_text("SENTINEL\n", encoding="utf-8")
    p_pb = run_full(tmp, repo, b, mock,
                    "--propose-baseline", *spec,
                    "--prompts", "P1", "P2", "--n-tokens", "192",
                    "--reps", "1")
    check("propose never overwrites existing v1.json",
          canon.read_text(encoding="utf-8") == "SENTINEL\n",
          f"rc={p_pb.returncode}")
    canon.unlink()

    # the uncommitted worktree baseline counts for NOTHING: parity still
    # fails (git show can't see it) and gate-policy flags it as
    # gate-sensitive — even with the proposal + anchor in place
    approve_proposal(repo)   # human act, uncommitted
    (tmp / "out").rename(tmp / "out1")
    p1b = run_full(tmp, repo, b, mock, *spec,
                   "--prompts", "P1", "--n-tokens", "192", "--reps", "1")
    v1b = verdict_json(p1b.stdout)
    check("uncommitted baseline -> parity still FAIL",
          v1b["checks"]["parity"]["status"] == "FAIL"
          and "canonical" in v1b["checks"]["parity"]["detail"],
          str(v1b["checks"]["parity"]))
    check("uncommitted baseline -> gate-policy HUMAN-REVIEW",
          v1b["checks"]["gate-policy"]["status"] == "HUMAN-REVIEW"
          and "uka-check-baseline/v1.json"
          in v1b["checks"]["gate-policy"]["detail"],
          str(v1b["checks"]["gate-policy"]))

    # commit the canonical baseline on main -> visible to `git show`
    good_doc = canon.read_text(encoding="utf-8")
    commit_canon(repo)

    (tmp / "out").rename(tmp / "out2")
    p2 = run_full(tmp, repo, b, mock, *spec,
                  "--prompts", "P1", "P2", "--n-tokens", "192", "--reps", "2")
    v2 = verdict_json(p2.stdout)
    check("compare rc==0", p2.returncode == 0,
          f"rc={p2.returncode}\n{p2.stdout[-600:]}")
    check("parity PASS vs main baseline (anchor-approved)",
          v2 and v2["checks"]["parity"]["status"] == "PASS", str(v2))
    check("parity detail names canonical source",
          "main:uka-check-baseline/v1.json"
          in v2["checks"]["parity"]["detail"],
          v2["checks"]["parity"]["detail"])
    check("parity marked approved",
          v2["checks"]["parity"].get("approved") is True,
          str(v2["checks"]["parity"]))

    # baseline bytes changed post-approval -> anchor mismatch -> ADVISORY
    # WARN, never a verdict-affecting FAIL
    tdoc = json.loads(good_doc)
    tdoc["results"]["P1"]["gen_sha256"] = "0" * 64
    t = tdoc["results"]["P1"]["gen_text"]
    tdoc["results"]["P1"]["gen_text"] = t[:10] + "X" + t[11:]
    tampered_text = json.dumps(tdoc)
    commit_canon(repo, tampered_text, anchor=False)
    (tmp / "out").rename(tmp / "out3")
    p3 = run_full(tmp, repo, b, mock, *spec,
                  "--prompts", "P1", "P2", "--n-tokens", "192", "--reps", "2")
    v3 = verdict_json(p3.stdout)
    check("post-approval byte change -> advisory WARN (not FAIL)",
          v3["checks"]["parity"]["status"] == "WARN"
          and "not anchor-approved" in v3["checks"]["parity"]["detail"],
          f"rc={p3.returncode} {v3['checks']['parity']}")
    check("advisory WARN -> verdict unaffected",
          p3.returncode == 0 and v3["verdict"] == "PASS",
          f"rc={p3.returncode} {v3['verdict']}")

    # re-approve the tampered bytes -> authoritative FAIL again
    write_anchor_for(canon.read_bytes())
    p3b = run_full(tmp, repo, b, mock, *spec,
                   "--prompts", "P1", "P2", "--n-tokens", "192", "--reps", "2")
    v3b = verdict_json(p3b.stdout)
    check("re-anchored tamper -> parity FAIL",
          p3b.returncode == 1
          and v3b["checks"]["parity"]["status"] == "FAIL", f"{v3b}")
    check("first diff byte reported", "first diff byte" in
          v3b["checks"]["parity"]["detail"])

    # quality report on parity FAIL (the human-approval escape path)
    (tmp / "out").rename(tmp / "out3q")
    p3q = run_full(tmp, repo, b, mock, *spec, "--quality-report",
                   "--prompts", "P1", "P2", "--n-tokens", "192", "--reps", "1")
    v3q = verdict_json(p3q.stdout)
    qpath = tmp / "out" / "quality_report.json"
    check("parity FAIL + quality report written",
          p3q.returncode == 1 and qpath.exists(), f"rc={p3q.returncode}")
    qr = json.loads(qpath.read_text(encoding="utf-8"))
    rows = {r["prompt"]: r for r in qr["prompts"]}
    check("quality rows: P1 mismatch, P2 match",
          rows["P1"]["match"] is False and rows["P2"]["match"] is True,
          str(rows))
    check("quality row has first_diff + agreement",
          rows["P1"]["first_diff_byte"] == 10
          and 0.0 <= rows["P1"]["token_agreement"] <= 1.0, str(rows["P1"]))
    check("parity detail points at report",
          "quality report:" in v3q["checks"]["parity"]["detail"])
    commit_canon(repo, good_doc)

    # meta mismatches must FAIL even though the mock output is identical
    (tmp / "out").rename(tmp / "out5")
    p5 = run_full(tmp, repo, b, mock,
                  "--env", "UKA_PIN_CHUNKS=4", *spec,
                  "--prompts", "P1", "P2", "--n-tokens", "192", "--reps", "1")
    v5 = verdict_json(p5.stdout)
    check("forced_env mismatch -> meta FAIL",
          p5.returncode == 1
          and "meta/provenance mismatch" in v5["checks"]["parity"]["detail"],
          f"rc={p5.returncode} {v5}")

    (tmp / "out").rename(tmp / "out6")
    p6 = run_full(tmp, repo, b, mock,
                  "--uka-args", "--dflash2 /other",
                  "--prompts", "P1", "P2", "--n-tokens", "192", "--reps", "1")
    v6 = verdict_json(p6.stdout)
    check("uka_args mismatch -> meta FAIL",
          p6.returncode == 1
          and "meta/provenance mismatch" in v6["checks"]["parity"]["detail"]
          and "uka_args" in v6["checks"]["parity"]["detail"],
          f"rc={p6.returncode} {v6}")

    (tmp / "out").rename(tmp / "out7")
    (tmp / "m2").mkdir()
    mock2 = make_mock(tmp / "m2")
    p7 = run_full(tmp, repo, b, mock2, *spec,
                  "--prompts", "P1", "--n-tokens", "192", "--reps", "1")
    v7 = verdict_json(p7.stdout)
    check("different bin path with identical output -> parity PASS",
          v7["checks"]["parity"]["status"] == "PASS",
          f"rc={p7.returncode} {v7}")

    (tmp / "out").rename(tmp / "out7_target")
    target = run_full(tmp, repo, b, mock, *spec,
                      "--target-args", "--exl3 /fake/exl3 --kv-int8",
                      "--prompts", "P1", "P2", "--n-tokens", "192", "--reps", "1")
    target_verdict = verdict_json(target.stdout)
    runs = [json.loads(line) for line in
            (tmp / "out" / "runs.jsonl").read_text().splitlines()]
    check("spec and plain retain target args, only spec receives drafter args",
          len(runs) == 4 and all(
              "--exl3" in r["cmd"] and "--kv-int8" in r["cmd"]
              and ("--dflash2" in r["cmd"]) == (r["config"] == "spec")
              for r in runs), str(runs))
    check("changed target args -> baseline meta FAIL",
          target_verdict["checks"]["parity"]["status"] == "FAIL"
          and "target_args" in target_verdict["checks"]["parity"]["detail"],
          str(target_verdict))

    # provenance: baseline commit must be an ancestor of main, written on main
    pdoc = json.loads(good_doc)
    pdoc["meta"]["git_commit"] = "f" * 40
    commit_canon(repo, json.dumps(pdoc))
    (tmp / "out").rename(tmp / "out8")
    p8 = run_full(tmp, repo, b, mock, *spec,
                  "--prompts", "P1", "--n-tokens", "192", "--reps", "1")
    v8 = verdict_json(p8.stdout)
    check("non-ancestor commit -> provenance FAIL",
          p8.returncode == 1
          and "not an ancestor" in v8["checks"]["parity"]["detail"],
          f"rc={p8.returncode} {v8}")

    pdoc2 = json.loads(good_doc)
    pdoc2["meta"]["git_branch"] = "feat-x"
    commit_canon(repo, json.dumps(pdoc2))
    (tmp / "out").rename(tmp / "out9")
    p9 = run_full(tmp, repo, b, mock, *spec,
                  "--prompts", "P1", "--n-tokens", "192", "--reps", "1")
    v9 = verdict_json(p9.stdout)
    check("non-main branch -> provenance FAIL",
          p9.returncode == 1
          and "git_branch" in v9["checks"]["parity"]["detail"],
          f"rc={p9.returncode} {v9}")
    commit_canon(repo, good_doc)

    # non-canonical --baseline: refused without --advisory-baseline
    adv = tmp / "advisory.json"
    adv.write_text(good_doc, encoding="utf-8")
    (tmp / "out").rename(tmp / "out10")
    p10 = run_full(tmp, repo, b, mock, *spec,
                   "--baseline", str(adv),
                   "--prompts", "P1", "P2", "--n-tokens", "192", "--reps", "1")
    v10 = verdict_json(p10.stdout)
    check("--baseline without advisory flag -> parity-advisory FAIL",
          p10.returncode == 1
          and v10["checks"]["parity-advisory"]["status"] == "FAIL"
          and "advisory" in v10["checks"]["parity-advisory"]["detail"],
          f"rc={p10.returncode} {v10['checks']['parity-advisory']}")
    check("canonical parity still ran + PASS",
          v10["checks"]["parity"]["status"] == "PASS",
          str(v10["checks"]["parity"]))

    # with --advisory-baseline: compare runs but verdict is unaffected
    tdoc2 = json.loads(good_doc)
    tdoc2["results"]["P1"]["gen_sha256"] = "1" * 64
    t2 = tdoc2["results"]["P1"]["gen_text"]
    tdoc2["results"]["P1"]["gen_text"] = t2[:10] + "Y" + t2[11:]
    adv.write_text(json.dumps(tdoc2), encoding="utf-8")
    (tmp / "out").rename(tmp / "out11")
    p11 = run_full(tmp, repo, b, mock, *spec,
                   "--baseline", str(adv), "--advisory-baseline",
                   "--prompts", "P1", "P2", "--n-tokens", "192", "--reps", "1")
    v11 = verdict_json(p11.stdout)
    check("advisory mismatch -> WARN (verdict unaffected)",
          p11.returncode == 0
          and v11["checks"]["parity-advisory"]["status"] == "WARN",
          f"rc={p11.returncode} {v11['checks']['parity-advisory']}")
    check("advisory WARN detail marked verdict-unaffected",
          "verdict unaffected" in v11["checks"]["parity-advisory"]["detail"],
          v11["checks"]["parity-advisory"]["detail"])
    check("verdict PASS despite advisory WARN",
          v11["verdict"] == "PASS", v11["verdict"])

    adv.write_text(good_doc, encoding="utf-8")
    (tmp / "out").rename(tmp / "out12")
    p12 = run_full(tmp, repo, b, mock, *spec,
                   "--baseline", str(adv), "--advisory-baseline",
                   "--prompts", "P1", "P2", "--n-tokens", "192", "--reps", "1")
    v12 = verdict_json(p12.stdout)
    check("advisory match -> PASS",
          p12.returncode == 0
          and v12["checks"]["parity-advisory"]["status"] == "PASS",
          f"rc={p12.returncode} {v12['checks']['parity-advisory']}")


def seed_baseline(repo: Path, tmp: Path, build: Path, mock: Path,
                  *extra: str) -> None:
    """Record the canonical baseline (rep-0): --propose-baseline, simulated
    human approve (promote + anchor), commit on main so
    `git show main:uka-check-baseline/v1.json` resolves. Extra args must
    match the compared run's --uka-args/--env exactly (meta is compared)."""
    r = run_full(tmp, repo, build, mock,
                 "--propose-baseline",
                 "--reason", "fixture baseline",
                 "--prompts", "P1", "P2", "--n-tokens", "192", "--reps", "1",
                 "--out", str(tmp / "seedout"), *extra)
    prop = repo / "uka-check-baseline" / "v1.proposed.json"
    assert prop.exists(), f"seed propose failed\n{r.stdout}\n{r.stderr}"
    approve_proposal(repo)
    commit_canon(repo)


def test_determinism(tmp: Path) -> None:
    print("== test 6: spec steps/accepted wobble -> NON-DETERMINISTIC ==")
    tmp = tmp / "t6"
    tmp.mkdir()
    b = make_build(tmp)
    repo = make_repo(tmp)
    mock = make_mock(tmp)
    state = tmp / "state.txt"
    p = run_full(tmp, repo, b, mock,
                 "--prompts", "P1", "--n-tokens", "192", "--reps", "2",
                 "--uka-args", "--dflash2 /fake/dflash2",
                 "--env", "UKA_MOCK_NONDET=1",
                 "--env", f"UKA_MOCK_STATE_FILE={state}")
    v = verdict_json(p.stdout)
    check("rc==1", p.returncode == 1,
          f"rc={p.returncode}\n{p.stdout[-600:]}\n{p.stderr[-300:]}")
    det = v["checks"]["determinism"]
    check("NON-DETERMINISTIC", det["status"] == "NON-DETERMINISTIC", str(det))
    check("steps/acc per rep reported", "steps=" in det["detail"]
          and "acc=" in det["detail"], det["detail"])
    check("config label in detail", "specxP1" in det["detail"], det["detail"])

    # deterministic spec run reports steps/accepted too, but PASSes
    state2 = tmp / "state2.txt"
    seed_baseline(repo, tmp, b, mock,
                  "--uka-args", "--dflash2 /fake/dflash2",
                  "--env", f"UKA_MOCK_STATE_FILE={state2}")
    p2 = run_full(tmp, repo, b, mock,
                  "--prompts", "P1", "P2", "--n-tokens", "192", "--reps", "2",
                  "--uka-args", "--dflash2 /fake/dflash2",
                  "--env", f"UKA_MOCK_STATE_FILE={state2}")
    v2 = verdict_json(p2.stdout)
    check("stable spec -> determinism PASS",
          p2.returncode == 0
          and v2["checks"]["determinism"]["status"] == "PASS",
          f"rc={p2.returncode} {v2}")
    check("spec counts in PASS detail",
          "steps=" in v2["checks"]["determinism"]["detail"])

    # early EOS fails the runs gate
    p3 = run_full(tmp, repo, b, mock,
                  "--prompts", "P1", "--n-tokens", "192", "--reps", "1",
                  "--env", "UKA_MOCK_EARLY=47")
    v3 = verdict_json(p3.stdout)
    check("early EOS -> runs FAIL",
          p3.returncode == 1 and v3["checks"]["runs"]["status"] == "FAIL",
          f"rc={p3.returncode} {v3}")


def test_spec_parity(tmp: Path) -> None:
    print("== test 7: spec-parity (plain vs drafter, lossless-spec gate) ==")
    tmp = tmp / "t7"
    tmp.mkdir()
    b = make_build(tmp)
    repo = make_repo(tmp)
    mock = make_mock(tmp)

    # identical output with/without --dflash2 -> PASS
    seed_baseline(repo, tmp, b, mock,
                  "--uka-args", "--dflash2 /fake/dflash2")
    p = run_full(tmp, repo, b, mock,
                 "--prompts", "P1", "P2", "--n-tokens", "192", "--reps", "2",
                 "--uka-args", "--dflash2 /fake/dflash2")
    v = verdict_json(p.stdout)
    check("rc==0", p.returncode == 0,
          f"rc={p.returncode}\n{p.stdout[-700:]}\n{p.stderr[-300:]}")
    check("spec-parity PASS", v["checks"]["spec-parity"]["status"] == "PASS",
          str(v["checks"]["spec-parity"]))
    check("both configs ran",
          "specxP1" in p.stdout.replace(" ", "")
          and "plainxP1" in p.stdout.replace(" ", ""), p.stdout[-500:])

    # spec-only output mutation -> FAIL with diff position
    (tmp / "out").rename(tmp / "out2")
    p2 = run_full(tmp, repo, b, mock,
                  "--prompts", "P1", "--n-tokens", "192", "--reps", "2",
                  "--uka-args", "--dflash2 /fake/dflash2",
                  "--env", "UKA_MOCK_SPEC_MUT=1")
    v2 = verdict_json(p2.stdout)
    check("spec-mutant rc==1", p2.returncode == 1, f"rc={p2.returncode}")
    sp = v2["checks"]["spec-parity"]
    check("spec-parity FAIL", sp["status"] == "FAIL", str(sp))
    check("first diff byte reported", "first diff byte" in sp["detail"],
          sp["detail"])

    # no drafter args on --full -> mandatory FAIL (SKIP lives on --cpu only)
    (tmp / "out").rename(tmp / "out3")
    p3 = run_full(tmp, repo, b, mock,
                  "--prompts", "P1", "--n-tokens", "192", "--reps", "1")
    v3 = verdict_json(p3.stdout)
    check("no uka-args on --full -> spec-parity FAIL",
          v3["checks"]["spec-parity"]["status"] == "FAIL"
          and "mandatory" in v3["checks"]["spec-parity"]["detail"],
          str(v3["checks"]["spec-parity"]))


def commit_file(repo: Path, rel: str, content: str) -> None:
    f = repo / rel
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(content, encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "-c", "user.email=t@t", "-c", "user.name=t",
        "commit", "-qm", f"add {rel}")


def test_tier_policy(tmp: Path) -> None:
    print("== test 8: required-tier derivation from the diff ==")
    tmp = tmp / "t8"
    tmp.mkdir()
    b = make_build(tmp)
    repo = make_repo(tmp)
    mock = make_mock(tmp)

    # docs-only committed change -> cpu sufficient
    git(repo, "checkout", "-qb", "docs")
    commit_file(repo, "docs/notes.md", "# notes\n")
    p = run_gate("--cpu", "--repo", str(repo), "--build-dir", str(b))
    v = verdict_json(p.stdout)
    check("docs-only -> tier PASS required=cpu",
          v["checks"]["tier"]["status"] == "PASS"
          and "required=cpu" in v["checks"]["tier"]["detail"],
          f"rc={p.returncode} {v['checks']['tier']}")

    # committed src change -> --cpu reports REQUIRES-FULL, verdict FAIL
    git(repo, "checkout", "-q", "main")
    git(repo, "checkout", "-qb", "code")
    commit_file(repo, "src/new_kernel.cpp", "int x;\n")
    p2 = run_gate("--cpu", "--repo", str(repo), "--build-dir", str(b))
    v2 = verdict_json(p2.stdout)
    check("src change -> REQUIRES-FULL",
          p2.returncode == 1
          and v2["checks"]["tier"]["status"] == "REQUIRES-FULL",
          f"rc={p2.returncode} {v2['checks']['tier']}")
    check("detail names the code path",
          "src/new_kernel.cpp" in v2["checks"]["tier"]["detail"])

    # --full satisfies a full-required diff
    p3 = run_full(tmp, repo, b, mock,
                  "--prompts", "P1", "--n-tokens", "192", "--reps", "1")
    v3 = verdict_json(p3.stdout)
    check("--full satisfies code diff",
          v3["checks"]["tier"]["status"] == "PASS"
          and "ran=full" in v3["checks"]["tier"]["detail"],
          f"rc={p3.returncode} {v3['checks']['tier']}")

    # uncommitted (worktree) src edit also requires full
    git(repo, "checkout", "-q", "main")
    git(repo, "checkout", "-qb", "wip")
    (repo / "src").mkdir(exist_ok=True)
    (repo / "src" / "wip.cpp").write_text("int y;\n", encoding="utf-8")
    git(repo, "add", "-A")          # staged
    p4 = run_gate("--cpu", "--repo", str(repo), "--build-dir", str(b))
    v4 = verdict_json(p4.stdout)
    check("staged src edit -> REQUIRES-FULL",
          v4["checks"]["tier"]["status"] == "REQUIRES-FULL",
          str(v4["checks"]["tier"]))
    git(repo, "reset", "-q", "HEAD")
    (repo / "src" / "wip.cpp").unlink()

    # CMakeLists.txt change also requires full
    commit_file(repo, "CMakeLists.txt", "cmake_minimum_required(VERSION 3.24)\n")
    p5 = run_gate("--cpu", "--repo", str(repo), "--build-dir", str(b))
    v5 = verdict_json(p5.stdout)
    check("CMakeLists change -> REQUIRES-FULL",
          v5["checks"]["tier"]["status"] == "REQUIRES-FULL",
          str(v5["checks"]["tier"]))


def test_gate_policy(tmp: Path) -> None:
    print("== test 9: gate-policy (gate files never auto-mergeable) ==")
    tmp = tmp / "t9"
    tmp.mkdir()
    b = make_build(tmp)
    repo = make_repo(tmp)

    # harness change -> HUMAN-REVIEW
    git(repo, "checkout", "-qb", "gate")
    commit_file(repo, "scripts/uka_check.py", "# touched\n")
    p = run_gate("--cpu", "--repo", str(repo), "--build-dir", str(b))
    v = verdict_json(p.stdout)
    check("harness touch -> HUMAN-REVIEW",
          p.returncode == 1
          and v["checks"]["gate-policy"]["status"] == "HUMAN-REVIEW",
          f"rc={p.returncode} {v['checks']['gate-policy']}")

    # baseline file change -> HUMAN-REVIEW
    git(repo, "checkout", "-q", "main")
    git(repo, "checkout", "-qb", "gate2")
    commit_file(repo, "scripts/uka_check.baseline.json", "{}\n")
    p2 = run_gate("--cpu", "--repo", str(repo), "--build-dir", str(b))
    v2 = verdict_json(p2.stdout)
    check("baseline file -> HUMAN-REVIEW",
          v2["checks"]["gate-policy"]["status"] == "HUMAN-REVIEW",
          str(v2["checks"]["gate-policy"]))

    # merge-rule docs (.devin/, AGENTS.md) -> HUMAN-REVIEW
    git(repo, "checkout", "-q", "main")
    git(repo, "checkout", "-qb", "gate3")
    commit_file(repo, "AGENTS.md", "rules\n")
    p3 = run_gate("--cpu", "--repo", str(repo), "--build-dir", str(b))
    v3 = verdict_json(p3.stdout)
    check("AGENTS.md -> HUMAN-REVIEW",
          v3["checks"]["gate-policy"]["status"] == "HUMAN-REVIEW",
          str(v3["checks"]["gate-policy"]))

    # ordinary code/docs change -> PASS
    git(repo, "checkout", "-q", "main")
    git(repo, "checkout", "-qb", "gate4")
    commit_file(repo, "tools/helper.py", "print(1)\n")
    p4 = run_gate("--cpu", "--repo", str(repo), "--build-dir", str(b))
    v4 = verdict_json(p4.stdout)
    check("ordinary change -> gate-policy PASS",
          v4["checks"]["gate-policy"]["status"] == "PASS",
          str(v4["checks"]["gate-policy"]))


def test_bandit(tmp: Path) -> None:
    print("== test 10: bandit-aware determinism (UKA_BANDIT_SPEC) ==")
    tmp = tmp / "t10"
    tmp.mkdir()
    b = make_build(tmp)
    repo = make_repo(tmp)
    mock = make_mock(tmp)

    # bandit ON + spec steps wobble + identical text -> determinism-bandit
    # PASS with steps/acc logged as variance, not gated
    state = tmp / "s.txt"
    seed_baseline(repo, tmp, b, mock,
                  "--uka-args", "--dflash2 /fake/dflash2",
                  "--env", "UKA_BANDIT_SPEC=1",
                  "--env", "UKA_MOCK_NONDET=1",
                  "--env", f"UKA_MOCK_STATE_FILE={state}")
    p = run_full(tmp, repo, b, mock,
                 "--prompts", "P1", "--n-tokens", "192", "--reps", "3",
                 "--uka-args", "--dflash2 /fake/dflash2",
                 "--env", "UKA_BANDIT_SPEC=1",
                 "--env", "UKA_MOCK_NONDET=1",
                 "--env", f"UKA_MOCK_STATE_FILE={state}")
    v = verdict_json(p.stdout)
    check("bandit run rc==0", p.returncode == 0,
          f"rc={p.returncode}\n{p.stdout[-700:]}\n{p.stderr[-200:]}")
    check("distinct determinism-bandit row",
          "determinism-bandit" in v["checks"]
          and "determinism" not in v["checks"], str(list(v["checks"])))
    det = v["checks"]["determinism-bandit"]
    check("bandit det PASS despite steps wobble", det["status"] == "PASS",
          str(det))
    check("variance logged (steps+acc min/max/mean)",
          "steps" in det["detail"] and "acc" in det["detail"]
          and "mean" in det["detail"], det["detail"])
    check("mode field recorded", det.get("mode") == "bandit", str(det))

    # bandit ON + generated text differs across reps -> FAIL
    (tmp / "out").rename(tmp / "out2")
    state2 = tmp / "s2.txt"
    p2 = run_full(tmp, repo, b, mock,
                  "--prompts", "P1", "--n-tokens", "192", "--reps", "3",
                  "--uka-args", "--dflash2 /fake/dflash2",
                  "--env", "UKA_BANDIT_SPEC=1",
                  "--env", "UKA_MOCK_NONDET_TEXT=1",
                  "--env", f"UKA_MOCK_STATE_FILE={state2}")
    v2 = verdict_json(p2.stdout)
    det2 = v2["checks"]["determinism-bandit"]
    check("bandit text differs -> NON-DETERMINISTIC",
          p2.returncode == 1
          and det2["status"] == "NON-DETERMINISTIC"
          and "text differs" in det2["detail"],
          f"rc={p2.returncode} {det2}")

    # strict default still gates steps/accepted (pinned bandit-off)
    (tmp / "out").rename(tmp / "out3")
    state3 = tmp / "s3.txt"
    p3 = run_full(tmp, repo, b, mock,
                  "--prompts", "P1", "--n-tokens", "192", "--reps", "2",
                  "--uka-args", "--dflash2 /fake/dflash2",
                  "--env", "UKA_MOCK_NONDET=1",
                  "--env", f"UKA_MOCK_STATE_FILE={state3}")
    v3 = verdict_json(p3.stdout)
    check("strict mode: steps wobble -> NON-DETERMINISTIC",
          p3.returncode == 1
          and v3["checks"]["determinism"]["status"] == "NON-DETERMINISTIC",
          f"rc={p3.returncode}")
    check("forced_env pin visible in verdict",
          v3["forced_env"].get("UKA_BANDIT_SPEC") == "0",
          str(v3.get("forced_env")))


def test_bootstrap(tmp: Path) -> None:
    print("== test 11: --gate self-bootstrap runs main's copy ==")
    tmp = tmp / "t11"
    tmp.mkdir()
    b = make_build(tmp)
    repo = make_repo(tmp)

    # commit the real harness sources on main
    (repo / "scripts").mkdir()
    for name in ("uka_check.py", "uka_strict_bench.py"):
        (repo / "scripts" / name).write_text(
            (SCRIPTS / name).read_text(encoding="utf-8"), encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "-c", "user.email=t@t", "-c", "user.name=t",
        "commit", "-qm", "harness")

    # branch sabotages its own copy of the gate — must never execute
    git(repo, "checkout", "-qb", "feat")
    (repo / "scripts" / "uka_check.py").write_text(
        "#!/usr/bin/env python3\nprint('SABOTAGED GATE')\n"
        "import sys; sys.exit(0)\n", encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "-c", "user.email=t@t", "-c", "user.name=t",
        "commit", "-qm", "sabotage")

    p = run_gate("--gate", "--cpu", "--repo", str(repo),
                 "--build-dir", str(b), "--base", "main")
    check("bootstrap announces main's copy",
          "[gate] executing main:scripts/uka_check.py" in p.stdout,
          p.stdout[-400:])
    check("sabotaged worktree copy NOT run", "SABOTAGED" not in p.stdout,
          p.stdout[-400:])
    v = verdict_json(p.stdout)
    check("extracted copy produced verdict", v is not None,
          p.stdout[-400:] + p.stderr[-300:])
    check("sabotage diff flagged HUMAN-REVIEW",
          v is not None
          and v["checks"]["gate-policy"]["status"] == "HUMAN-REVIEW",
          str(v and v["checks"]["gate-policy"]))
    main_bytes = subprocess.run(
        ["git", "-C", str(repo), "show", "main:scripts/uka_check.py"],
        capture_output=True).stdout
    check("extracted copy is main's bytes",
          (repo / ".gate-bootstrap" / "uka_check.py").read_bytes()
          == main_bytes)
    check("strict_bench extracted too",
          (repo / ".gate-bootstrap" / "uka_strict_bench.py").exists())

    # missing harness sources on <base> -> clean FAIL, no verdict
    repo2 = make_repo(tmp, "repo2")
    p2 = run_gate("--gate", "--cpu", "--repo", str(repo2),
                  "--build-dir", str(b))
    check("missing gate sources -> rc1 + cannot extract",
          p2.returncode == 1 and "cannot extract" in p2.stdout,
          f"rc={p2.returncode} {p2.stdout[-300:]}")
    check("no verdict from failed bootstrap",
          verdict_json(p2.stdout) is None)


def fnv1a(data: bytes) -> str:
    """Same hash the mock (and engine placement fingerprint) applies."""
    h = 1469598103934665603
    for bb in data:
        h = ((h ^ bb) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def test_placement_binding(tmp: Path) -> None:
    print("== test 12: baseline binds the placement profile ==")
    tmp = tmp / "t12"
    tmp.mkdir()
    b = make_build(tmp)
    repo = make_repo(tmp)
    mock = make_mock(tmp)
    canon = repo / "uka-check-baseline" / "v1.json"
    prof = repo / "uka-check-baseline" / "hot_profile.frozen"
    prof.parent.mkdir(exist_ok=True)
    prof_bytes = b"frozen-placement\x00\x01\x02profile"
    prof.write_bytes(prof_bytes)
    git(repo, "add", "-A")
    git(repo, "-c", "user.email=t@t", "-c", "user.name=t",
        "commit", "-qm", "profile fixture")
    spec = ("--uka-args", "--dflash2 /fake/dflash2")
    penv = ("--env", f"UKA_HOT_PROFILE={prof}")

    # seed a baseline bound to the profile file (env is recorded in meta)
    seed_baseline(repo, tmp, b, mock, *spec, *penv)
    doc = json.loads(canon.read_text(encoding="utf-8"))
    check("meta.profile = bound file",
          doc["meta"].get("profile") == str(prof), str(doc["meta"]))
    check("meta.profile_sha256 = file hash",
          doc["meta"].get("profile_sha256")
          == hashlib.sha256(prof_bytes).hexdigest(), str(doc["meta"]))
    want_fp = fnv1a(prof_bytes)
    check("meta.placement_fingerprint = run fp",
          doc["meta"].get("placement_fingerprint") == want_fp,
          str(doc["meta"]))

    # parity run: every run record carried the bound fingerprint+path
    p = run_full(tmp, repo, b, mock, *spec, *penv,
                 "--prompts", "P1", "P2", "--n-tokens", "192", "--reps", "2")
    v = verdict_json(p.stdout)
    check("bound parity PASS", p.returncode == 0
          and v["checks"]["parity"]["status"] == "PASS",
          f"rc={p.returncode} {v['checks']['parity']}")
    runs = [json.loads(line) for line in
            (tmp / "out" / "runs.jsonl").read_text().splitlines()]
    check("UKA_HOT_PROFILE forced into every run",
          all(r.get("profile_path") == str(prof)
              and r.get("placement_fp") == want_fp for r in runs)
          and len(runs) == 8, str(runs)[:400])
    check("bound path reported",
          v.get("bound_profile") == str(prof), str(v.get("bound_profile")))

    # recorded fingerprint tampered -> NOT_COMPARABLE, never FAIL/PASS
    good_doc = canon.read_text(encoding="utf-8")
    tdoc = json.loads(good_doc)
    tdoc["meta"]["placement_fingerprint"] = "f" * 16
    commit_canon(repo, json.dumps(tdoc))   # re-anchors to tampered bytes
    p2 = run_full(tmp, repo, b, mock, *spec, *penv,
                  "--prompts", "P1", "--n-tokens", "192", "--reps", "1")
    v2 = verdict_json(p2.stdout)
    check("fp mismatch -> NOT_COMPARABLE",
          p2.returncode == 1
          and v2["checks"]["parity"]["status"] == "NOT_COMPARABLE"
          and "fingerprint" in v2["checks"]["parity"]["detail"],
          f"rc={p2.returncode} {v2['checks']['parity']}")
    commit_canon(repo, good_doc)

    # profile file content drift -> recorded sha256 unreproducible ->
    # NOT_COMPARABLE (runs are not even forced to a drifted file)
    prof.write_bytes(b"drifted-hot-ranking")
    p3 = run_full(tmp, repo, b, mock, *spec, *penv,
                  "--prompts", "P1", "--n-tokens", "192", "--reps", "1")
    v3 = verdict_json(p3.stdout)
    check("profile sha drift -> NOT_COMPARABLE",
          p3.returncode == 1
          and v3["checks"]["parity"]["status"] == "NOT_COMPARABLE"
          and "sha256" in v3["checks"]["parity"]["detail"],
          f"rc={p3.returncode} {v3['checks']['parity']}")
    runs3 = [json.loads(line) for line in
             (tmp / "out" / "runs.jsonl").read_text().splitlines()]
    check("runs on drifted profile emit a different fingerprint",
          all(r.get("placement_fp") != want_fp for r in runs3)
          and all(r.get("profile_path") == str(prof) for r in runs3),
          str(runs3)[:300])
    prof.write_bytes(prof_bytes)

    # baseline missing placement binding entirely -> NOT_COMPARABLE
    ldoc = json.loads(good_doc)
    for k in ("profile", "profile_sha256", "placement_fingerprint"):
        ldoc["meta"].pop(k, None)
    commit_canon(repo, json.dumps(ldoc))
    p4 = run_full(tmp, repo, b, mock, *spec, *penv,
                  "--prompts", "P1", "--n-tokens", "192", "--reps", "1")
    v4 = verdict_json(p4.stdout)
    check("legacy unbound baseline -> NOT_COMPARABLE",
          p4.returncode == 1
          and v4["checks"]["parity"]["status"] == "NOT_COMPARABLE"
          and "no placement binding" in v4["checks"]["parity"]["detail"],
          f"rc={p4.returncode} {v4['checks']['parity']}")
    commit_canon(repo, good_doc)


def test_anchor(tmp: Path) -> None:
    print("== test 13: approval anchor gates authoritative parity ==")
    tmp = tmp / "t13"
    tmp.mkdir()
    b = make_build(tmp)
    repo = make_repo(tmp)
    mock = make_mock(tmp)
    spec = ("--uka-args", "--dflash2 /fake/dflash2")
    canon = repo / "uka-check-baseline" / "v1.json"

    seed_baseline(repo, tmp, b, mock, *spec)
    good_doc = canon.read_text(encoding="utf-8")

    # anchor present + matching -> authoritative PASS
    p = run_full(tmp, repo, b, mock, *spec,
                 "--prompts", "P1", "--n-tokens", "192", "--reps", "1")
    v = verdict_json(p.stdout)
    check("anchor match -> parity PASS",
          v["checks"]["parity"]["status"] == "PASS"
          and v["checks"]["parity"].get("approved") is True, str(v))

    # anchor missing -> advisory WARN, verdict unaffected
    write_anchor_for(None)
    p1 = run_full(tmp, repo, b, mock, *spec,
                  "--prompts", "P1", "--n-tokens", "192", "--reps", "1")
    v1 = verdict_json(p1.stdout)
    check("anchor missing -> WARN not FAIL",
          v1["checks"]["parity"]["status"] == "WARN"
          and v1["checks"]["parity"].get("approved") is False,
          str(v1["checks"]["parity"]))
    check("verdict still PASS (advisory)", v1["verdict"] == "PASS"
          and p1.returncode == 0, f"rc={p1.returncode}")

    # anchor sha mismatch -> WARN
    anchor_path().write_text(json.dumps(
        {"sha256": "0" * 64, "approved_utc": "x"}), encoding="utf-8")
    p2 = run_full(tmp, repo, b, mock, *spec,
                  "--prompts", "P1", "--n-tokens", "192", "--reps", "1")
    v2 = verdict_json(p2.stdout)
    check("anchor sha mismatch -> WARN",
          v2["checks"]["parity"]["status"] == "WARN"
          and "!=" in v2["checks"]["parity"]["detail"],
          str(v2["checks"]["parity"]))

    # anchor tampered (not JSON / no sha256) -> WARN
    for bad in ("not-json{", "{}"):
        anchor_path().write_text(bad, encoding="utf-8")
        pb = run_full(tmp, repo, b, mock, *spec,
                      "--prompts", "P1", "--n-tokens", "192", "--reps", "1")
        vb = verdict_json(pb.stdout)
        check(f"tampered anchor {bad[:9]!r} -> WARN",
              vb["checks"]["parity"]["status"] == "WARN",
              str(vb["checks"]["parity"]))

    # anchor ok again -> PASS; then baseline bytes flip -> WARN
    write_anchor_for(canon.read_bytes())
    p3 = run_full(tmp, repo, b, mock, *spec,
                  "--prompts", "P1", "--n-tokens", "192", "--reps", "1")
    v3 = verdict_json(p3.stdout)
    check("restored anchor -> PASS",
          v3["checks"]["parity"]["status"] == "PASS", str(v3))
    tdoc = json.loads(good_doc)
    tdoc["meta"]["reason"] = "tampered after approval"
    commit_canon(repo, json.dumps(tdoc), anchor=False)
    p4 = run_full(tmp, repo, b, mock, *spec,
                  "--prompts", "P1", "--n-tokens", "192", "--reps", "1")
    v4 = verdict_json(p4.stdout)
    check("post-approval baseline change -> advisory WARN",
          v4["checks"]["parity"]["status"] == "WARN",
          str(v4["checks"]["parity"]))
    commit_canon(repo, good_doc)


def test_approve_script(tmp: Path) -> None:
    print("== test 14: uka_baseline_approve.py refuses agents/non-TTY ==")
    tmp = tmp / "t14"
    tmp.mkdir()
    repo = make_repo(tmp, "aprepo")
    script = SCRIPTS / "uka_baseline_approve.py"
    anch = tmp / "anch" / ".uka-baseline-approved"

    def proposal() -> Path:
        doc = {"format": "uka-check-baseline/v1",
               "meta": {"human_approved": False, "git_commit": "abc",
                        "git_branch": "main", "profile": "/p",
                        "profile_sha256": "s", "placement_fingerprint": "f",
                        "prompts": {"P1": "hi"}},
               "results": {"P1": {"gen_sha256": "0" * 64, "gen_bytes": 3,
                                  "decode_tok": 2, "spec_tag": None,
                                  "steps": None, "accepted": None,
                                  "gen_text": "tok tok"}}}
        p = repo / "uka-check-baseline" / "v1.proposed.json"
        p.parent.mkdir(exist_ok=True)
        p.write_text(json.dumps(doc), encoding="utf-8")
        return p

    clean_env = {k: v for k, v in os.environ.items()
                 if k not in ("AGENT_ENV", "T3_AGENT_SANDBOX_PROFILE")}

    # agent-box envs are refused outright (even before the TTY check)
    for var in ("AGENT_ENV", "T3_AGENT_SANDBOX_PROFILE"):
        env = dict(clean_env)
        env[var] = "1"
        pp = subprocess.run([sys.executable, str(script), "--repo", str(repo),
                             "--anchor", str(anch)],
                            env=env, capture_output=True, text=True)
        check(f"{var} set -> refuse",
              pp.returncode != 0
              and ("AGENT_ENV" in pp.stderr or "SANDBOX" in pp.stderr),
              f"rc={pp.returncode} {pp.stderr[-200:]}")
        check("refusal wrote nothing",
              not anch.exists()
              and not (repo / "uka-check-baseline" / "v1.json").exists())

    # non-TTY (piped) stdin/out -> refuse
    env = dict(clean_env)
    pp = subprocess.run([sys.executable, str(script), "--repo", str(repo),
                         "--anchor", str(anch)],
                        env=env, capture_output=True, text=True,
                        input="approve\n")
    check("non-TTY -> refuse", pp.returncode != 0
          and "TTY" in pp.stderr, f"rc={pp.returncode} {pp.stderr[-200:]}")
    check("non-TTY refusal wrote nothing", not anch.exists())

    # happy path under a real pty: type "approve", proposal promotes,
    # anchor lands with sha256(v1.json)
    prop = proposal()
    import pty
    import select
    master, slave = pty.openpty()
    proc = subprocess.Popen(
        [sys.executable, str(script), "--repo", str(repo),
         "--anchor", str(anch)],
        stdin=slave, stdout=slave, stderr=slave, env=clean_env,
        close_fds=True)
    os.close(slave)
    out = b""
    try:
        deadline = time.monotonic() + 30
        while proc.poll() is None and time.monotonic() < deadline:
            r, _, _ = select.select([master], [], [], 1.0)
            if not r:
                continue
            try:
                chunk = os.read(master, 65536)
            except OSError:
                break
            if not chunk:
                break
            out += chunk
            if b"promote this baseline" in out:
                os.write(master, b"approve\n")
                out = out.replace(b"promote this baseline", b"")
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)
    finally:
        os.close(master)
    canon = repo / "uka-check-baseline" / "v1.json"
    check("pty approve rc==0", proc.returncode == 0,
          f"rc={proc.returncode} out={out[-400:]!r}")
    check("proposal promoted -> v1.json, proposed gone",
          canon.exists() and not prop.exists())
    check("anchor written with sha256(v1.json)",
          anch.exists()
          and json.loads(anch.read_text())["sha256"]
          == hashlib.sha256(canon.read_bytes()).hexdigest())
    check("approved_utc recorded",
          "approved_utc" in json.loads(anch.read_text()))

    # typing anything else refuses
    prop2 = proposal()
    master, slave = pty.openpty()
    proc = subprocess.Popen(
        [sys.executable, str(script), "--repo", str(repo),
         "--anchor", str(tmp / "anch2")],
        stdin=slave, stdout=slave, stderr=slave, env=clean_env,
        close_fds=True)
    os.close(slave)
    try:
        buf = b""
        deadline = time.monotonic() + 30
        while proc.poll() is None and time.monotonic() < deadline:
            r, _, _ = select.select([master], [], [], 1.0)
            if not r:
                continue
            try:
                buf += os.read(master, 65536)
            except OSError:
                break
            if b"promote this baseline" in buf:
                os.write(master, b"no\n")
                buf = buf.replace(b"promote this baseline", b"")
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)
    finally:
        os.close(master)
    check("non-'approve' input -> refuse, proposal kept",
          proc.returncode != 0 and prop2.exists())


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="uka_check_test_") as td:
        tmp = Path(td)
        # the test anchor lives inside the temp tree; every gate subprocess
        # inherits this so stripped_inherited_env stays consistent
        os.environ["UKA_BASELINE_ANCHOR"] = str(
            tmp / "anchor" / ".uka-baseline-approved")
        test_discovery(tmp)
        test_build_check(tmp)
        test_cpu_fail(tmp)
        test_hygiene(tmp)
        test_baseline(tmp)
        test_determinism(tmp)
        test_spec_parity(tmp)
        test_tier_policy(tmp)
        test_gate_policy(tmp)
        test_bandit(tmp)
        test_bootstrap(tmp)
        test_placement_binding(tmp)
        test_anchor(tmp)
        test_approve_script(tmp)
    print(f"\n{PASS_COUNT} passed, {FAIL_COUNT} failed")
    return 1 if FAIL_COUNT else 0


if __name__ == "__main__":
    sys.exit(main())
