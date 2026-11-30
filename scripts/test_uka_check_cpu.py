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
  5. baseline    mock-uka --write-baseline records uka-check-baseline/v1
                 incl. git_commit; --baseline -> parity PASS; mutated output
                 -> parity FAIL w/ "first diff byte"; meta mismatch (different
                 --env/--uka-args/bin) -> parity FAIL "meta mismatch"
  6. determinism UKA_MOCK_NONDET (steps/accepted wobble per rep, spec
                 active via --uka-args --dflash2) -> NON-DETERMINISTIC, rc 1
  7. spec-parity plain vs drafter runs bit-identical -> PASS; a spec-only
                 mutation (UKA_MOCK_SPEC_MUT) -> FAIL; no --uka-args -> SKIP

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


def make_repo(tmp: Path) -> Path:
    """A tiny committed git repo (branch `main`) for the hygiene checks."""
    repo = tmp / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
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


def test_baseline(tmp: Path) -> None:
    print("== test 5: baseline write / meta validation / compare / mismatch ==")
    tmp = tmp / "t5"
    tmp.mkdir()
    b = make_build(tmp)
    repo = make_repo(tmp)
    mock = make_mock(tmp)
    base = tmp / "baseline.json"

    p = run_full(tmp, repo, b, mock,
                 "--write-baseline", str(base),
                 "--prompts", "P1", "P2", "--n-tokens", "192", "--reps", "2")
    v = verdict_json(p.stdout)
    check("write-baseline rc==0", p.returncode == 0,
          f"rc={p.returncode}\n{p.stdout[-600:]}\n{p.stderr[-300:]}")
    doc = json.loads(base.read_text(encoding="utf-8"))
    check("baseline format", doc["format"] == "uka-check-baseline/v1")
    check("baseline has P1+P2 sha256",
          doc["results"]["P1"]["gen_sha256"]
          and doc["results"]["P2"]["gen_sha256"])
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    check("git_commit recorded",
          doc["meta"].get("git_commit") == head, str(doc["meta"]))
    check("meta has bin/model/env fields",
          all(k in doc["meta"] for k in
              ("bin", "model", "uka_args", "forced_env",
               "stripped_inherited_env", "n_tokens", "temp", "seed")))
    check("write mode parity SKIP",
          v and v["checks"]["parity"]["status"] == "SKIP", str(v))
    check("determinism PASS on write run",
          v["checks"]["determinism"]["status"] == "PASS", str(v))
    check("spec-parity SKIP (no uka-args)",
          v["checks"]["spec-parity"]["status"] == "SKIP", str(v))

    (tmp / "out").rename(tmp / "out2")
    p2 = run_full(tmp, repo, b, mock,
                  "--baseline", str(base),
                  "--prompts", "P1", "P2", "--n-tokens", "192", "--reps", "2")
    v2 = verdict_json(p2.stdout)
    check("compare rc==0", p2.returncode == 0,
          f"rc={p2.returncode}\n{p2.stdout[-600:]}")
    check("parity PASS vs baseline",
          v2 and v2["checks"]["parity"]["status"] == "PASS", str(v2))

    # sha mismatch with meta intact: tamper the recorded sha256
    tampered = tmp / "tampered.json"
    tdoc = json.loads(base.read_text(encoding="utf-8"))
    tdoc["results"]["P1"]["gen_sha256"] = "0" * 64
    t = tdoc["results"]["P1"]["gen_text"]
    tdoc["results"]["P1"]["gen_text"] = t[:10] + "X" + t[11:]
    tampered.write_text(json.dumps(tdoc), encoding="utf-8")
    (tmp / "out").rename(tmp / "out3")
    p3 = run_full(tmp, repo, b, mock,
                  "--baseline", str(tampered),
                  "--prompts", "P1", "P2", "--n-tokens", "192", "--reps", "2")
    v3 = verdict_json(p3.stdout)
    check("mutant rc==1", p3.returncode == 1, f"rc={p3.returncode}")
    check("parity FAIL", v3["checks"]["parity"]["status"] == "FAIL", str(v3))
    check("first diff byte reported", "first diff byte" in
          v3["checks"]["parity"]["detail"])

    (tmp / "out").rename(tmp / "out4")
    p4 = run_full(tmp, repo, b, mock,
                  "--baseline", str(tmp / "nonexistent.json"),
                  "--prompts", "P1", "--n-tokens", "192", "--reps", "1")
    v4 = verdict_json(p4.stdout)
    check("missing baseline -> FAIL",
          p4.returncode == 1
          and v4["checks"]["parity"]["status"] == "FAIL", str(v4))

    # meta mismatches must FAIL even though the mock output is identical
    (tmp / "out").rename(tmp / "out5")
    p5 = run_full(tmp, repo, b, mock,
                  "--baseline", str(base), "--env", "UKA_PIN_CHUNKS=4",
                  "--prompts", "P1", "P2", "--n-tokens", "192", "--reps", "1")
    v5 = verdict_json(p5.stdout)
    check("forced_env mismatch -> meta FAIL",
          p5.returncode == 1
          and "meta mismatch" in v5["checks"]["parity"]["detail"],
          f"rc={p5.returncode} {v5}")

    (tmp / "out").rename(tmp / "out6")
    p6 = run_full(tmp, repo, b, mock,
                  "--baseline", str(base),
                  "--uka-args", "--dflash2 /fake",
                  "--prompts", "P1", "P2", "--n-tokens", "192", "--reps", "1")
    v6 = verdict_json(p6.stdout)
    check("uka_args mismatch -> meta FAIL",
          p6.returncode == 1
          and "meta mismatch" in v6["checks"]["parity"]["detail"]
          and "uka_args" in v6["checks"]["parity"]["detail"],
          f"rc={p6.returncode} {v6}")

    (tmp / "out").rename(tmp / "out7")
    (tmp / "m2").mkdir()
    mock2 = make_mock(tmp / "m2")
    p7 = run_full(tmp, repo, b, mock2,
                  "--baseline", str(base),
                  "--prompts", "P1", "--n-tokens", "192", "--reps", "1")
    v7 = verdict_json(p7.stdout)
    check("bin path mismatch -> meta FAIL",
          p7.returncode == 1
          and "meta mismatch" in v7["checks"]["parity"]["detail"],
          f"rc={p7.returncode} {v7}")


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
    p2 = run_full(tmp, repo, b, mock,
                  "--prompts", "P1", "--n-tokens", "192", "--reps", "2",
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

    # no drafter args -> SKIP
    (tmp / "out").rename(tmp / "out3")
    p3 = run_full(tmp, repo, b, mock,
                  "--prompts", "P1", "--n-tokens", "192", "--reps", "1")
    v3 = verdict_json(p3.stdout)
    check("no uka-args -> spec-parity SKIP",
          v3["checks"]["spec-parity"]["status"] == "SKIP", str(v3))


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
    print(f"\n{PASS_COUNT} passed, {FAIL_COUNT} failed")
    return 1 if FAIL_COUNT else 0


if __name__ == "__main__":
    sys.exit(main())
