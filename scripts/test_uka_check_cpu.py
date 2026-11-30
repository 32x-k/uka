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
                 on main and read via `git show`; --write-baseline writes
                 only that path and requires --i-am-human/--reason; missing
                 canonical baseline -> parity FAIL (mandatory on --full);
                 meta/provenance/sha mismatches -> FAIL; --baseline <other>
                 is refused unless --advisory-baseline -> WARN-only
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

The mock uka binary is reused verbatim from test_strict_bench_cpu.py
(UKA_MOCK_SPEC_MUT mutates output only when spec flags are in argv).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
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
        ".gate-bootstrap/\nuka_check_out/\n", encoding="utf-8")
    (repo / "hello.txt").write_text("hello\n", encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "-c", "user.email=t@t", "-c", "user.name=t",
        "commit", "-qm", "init")
    return repo


def run_gate(*argv: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPTS / "uka_check.py"),
                           *argv], capture_output=True, text=True)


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

    repo = make_repo(tmp)
    p = run_gate("--cpu", "--repo", str(repo), "--build-dir", str(b))
    v = verdict_json(p.stdout)
    check("rc==0", p.returncode == 0, f"rc={p.returncode}\n{p.stdout[-500:]}")
    check("verdict PASS", v and v["verdict"] == "PASS", str(v))
    check("build check PASS", v["checks"]["build"]["status"] == "PASS", str(v))
    tr = {r["name"]: r["status"] for r in v["test_results"]}
    check("gpu test SKIP in --cpu", tr.get("uka-sample-test") == "SKIP", str(tr))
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


def commit_canon(repo: Path, doc_text: str | None = None) -> Path:
    """Commit the canonical baseline file on main (doc_text=None keeps the
    worktree copy as written by --write-baseline)."""
    canon = repo / "uka-check-baseline" / "v1.json"
    if doc_text is not None:
        canon.parent.mkdir(parents=True, exist_ok=True)
        canon.write_text(doc_text, encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "-c", "user.email=t@t", "-c", "user.name=t",
        "commit", "-qm", "baseline")
    return canon


def test_baseline(tmp: Path) -> None:
    print("== test 5: canonical baseline / advisory / mandatory on --full ==")
    tmp = tmp / "t5"
    tmp.mkdir()
    b = make_build(tmp)
    repo = make_repo(tmp)
    mock = make_mock(tmp)
    canon = repo / "uka-check-baseline" / "v1.json"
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

    # baseline write without human-approval flags is REFUSED
    (tmp / "out").rename(tmp / "out0")
    p0b = run_full(tmp, repo, b, mock,
                   "--write-baseline", str(canon), *spec,
                   "--prompts", "P1", "--n-tokens", "192", "--reps", "1")
    v0b = verdict_json(p0b.stdout)
    check("unapproved write refused",
          p0b.returncode == 1
          and "write refused" in v0b["checks"]["parity"]["detail"],
          f"rc={p0b.returncode} {v0b}")
    check("refused write wrote no file", not canon.exists())

    # even approved, a non-canonical --write-baseline target is refused
    (tmp / "out").rename(tmp / "out0c")
    stray = tmp / "stray.json"
    p0c = run_full(tmp, repo, b, mock,
                   "--write-baseline", str(stray),
                   "--i-am-human", "--reason", "nope",
                   *spec, "--prompts", "P1", "--n-tokens", "192", "--reps", "1")
    v0c = verdict_json(p0c.stdout)
    check("non-canonical write target refused",
          p0c.returncode == 1
          and "canonical" in v0c["checks"]["parity"]["detail"],
          f"rc={p0c.returncode} {v0c['checks']['parity']}")
    check("stray file not written", not stray.exists())

    # approved write to the canonical path
    (tmp / "out").rename(tmp / "out0d")
    p = run_full(tmp, repo, b, mock,
                 "--write-baseline", str(canon),
                 "--i-am-human", "--reason", "fp32 reorder approved",
                 *spec,
                 "--prompts", "P1", "P2", "--n-tokens", "192", "--reps", "2")
    v = verdict_json(p.stdout)
    check("write-baseline wrote canonical file", canon.exists(),
          f"rc={p.returncode}\n{p.stdout[-600:]}\n{p.stderr[-300:]}")
    doc = json.loads(canon.read_text(encoding="utf-8"))
    check("baseline format", doc["format"] == "uka-check-baseline/v1")
    check("baseline has P1+P2 sha256",
          doc["results"]["P1"]["gen_sha256"]
          and doc["results"]["P2"]["gen_sha256"])
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    check("git_commit recorded",
          doc["meta"].get("git_commit") == head, str(doc["meta"]))
    check("git_branch + reason recorded",
          doc["meta"].get("git_branch") == "main"
          and doc["meta"].get("reason") == "fp32 reorder approved"
          and doc["meta"].get("human_approved") is True, str(doc["meta"]))
    check("bandit pinned off in meta forced_env",
          doc["meta"]["forced_env"].get("UKA_BANDIT_SPEC") == "0",
          str(doc["meta"]["forced_env"]))
    check("meta has bin/model/env fields",
          all(k in doc["meta"] for k in
              ("bin", "model", "uka_args", "forced_env",
               "stripped_inherited_env", "n_tokens", "temp", "seed")))
    check("write mode parity SKIP",
          v and v["checks"]["parity"]["status"] == "SKIP", str(v))

    # the uncommitted worktree baseline counts for NOTHING: parity still
    # fails (git show can't see it) and gate-policy flags it as
    # gate-sensitive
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
    check("parity PASS vs main baseline",
          v2 and v2["checks"]["parity"]["status"] == "PASS", str(v2))
    check("parity detail names canonical source",
          "main:uka-check-baseline/v1.json"
          in v2["checks"]["parity"]["detail"],
          v2["checks"]["parity"]["detail"])

    # sha mismatch with meta intact: tamper the committed baseline on main
    tdoc = json.loads(good_doc)
    tdoc["results"]["P1"]["gen_sha256"] = "0" * 64
    t = tdoc["results"]["P1"]["gen_text"]
    tdoc["results"]["P1"]["gen_text"] = t[:10] + "X" + t[11:]
    tampered_text = json.dumps(tdoc)
    commit_canon(repo, tampered_text)
    (tmp / "out").rename(tmp / "out3")
    p3 = run_full(tmp, repo, b, mock, *spec,
                  "--prompts", "P1", "P2", "--n-tokens", "192", "--reps", "2")
    v3 = verdict_json(p3.stdout)
    check("mutant rc==1", p3.returncode == 1, f"rc={p3.returncode}")
    check("parity FAIL", v3["checks"]["parity"]["status"] == "FAIL", str(v3))
    check("first diff byte reported", "first diff byte" in
          v3["checks"]["parity"]["detail"])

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
    """Record the canonical baseline (rep-0) and commit it on main so
    `git show main:uka-check-baseline/v1.json` resolves. Extra args must
    match the compared run's --uka-args/--env exactly (meta is compared)."""
    canon = repo / "uka-check-baseline" / "v1.json"
    r = run_full(tmp, repo, build, mock,
                 "--write-baseline", str(canon),
                 "--i-am-human", "--reason", "fixture baseline",
                 "--prompts", "P1", "P2", "--n-tokens", "192", "--reps", "1",
                 "--out", str(tmp / "seedout"), *extra)
    assert canon.exists(), f"seed write failed\n{r.stdout}\n{r.stderr}"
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


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="uka_check_test_") as td:
        tmp = Path(td)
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
    print(f"\n{PASS_COUNT} passed, {FAIL_COUNT} failed")
    return 1 if FAIL_COUNT else 0


if __name__ == "__main__":
    sys.exit(main())
