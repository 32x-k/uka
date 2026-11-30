#!/usr/bin/env python3
"""CPU tests for scripts/uka_check.py — fixture files only, no model/GPU.

Standard library only. Scenarios:

  1. discovery   build/uka-*-test glob, executable filter, --only matching,
                 GPU_TESTS classification (SKIP in --cpu, run in --full)
  2. cpu-green   --cpu in a clean git repo with passing stubs -> rc 0,
                 UKA-CHECK: PASS + parseable UKA-CHECK-JSON line
  3. cpu-fail    one failing test stub -> rc 1, tests=FAIL
  4. hygiene     conflict marker -> FAIL; trailing whitespace in the
                 worktree diff -> FAIL (`git diff --check`)
  5. baseline    mock-uka --write-baseline records uka-check-baseline/v1;
                 second run --baseline -> parity PASS; UKA_MOCK_MUTATE=1
                 -> parity FAIL with "first diff byte"; exit codes 0/1
  6. determinism UKA_MOCK_NONDET (steps/accepted wobble per rep, spec
                 active via --uka-args --dflash2) -> NON-DETERMINISTIC, rc 1

The mock uka binary is reused verbatim from test_strict_bench_cpu.py.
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


def make_mock(tmp: Path) -> Path:
    mock = tmp / "uka_mock"
    mock.write_text(MOCK_UKA, encoding="utf-8")
    mock.chmod(0o755)
    return mock


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args],
                   check=True, capture_output=True)


def make_repo(tmp: Path) -> Path:
    """A tiny committed git repo to run the hygiene checks against."""
    repo = tmp / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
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
    b = tmp / "build"
    b.mkdir()
    make_stub(b / "uka-bandit-test")
    make_stub(b / "uka-suffix-test")
    make_stub(b / "uka-sample-test")          # GPU_TESTS member
    (b / "uka-broken-test").write_text("not executable\n")   # no +x
    make_stub(b / "uka")                                  # not a *-test
    found = [p.name for p in uka_check.discover_test_binaries(b)]
    check("discovers executable uka-*-test only",
          found == ["uka-bandit-test", "uka-sample-test", "uka-suffix-test"],
          str(found))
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

    p3 = run_gate("--cpu", "--repo", str(repo), "--build-dir", str(tmp / "nope"))
    v3 = verdict_json(p3.stdout)
    check("missing build dir -> tests FAIL",
          p3.returncode == 1 and v3["checks"]["tests"]["status"] == "FAIL")


def test_cpu_fail(tmp: Path) -> None:
    print("== test 3: failing test stub fails the gate ==")
    tmp = tmp / "t3"
    tmp.mkdir()
    b = tmp / "build"
    b.mkdir()
    make_stub(b / "uka-ok-test")
    make_stub(b / "uka-bad-test", rc=3, msg="boom")
    repo = make_repo(tmp)
    p = run_gate("--cpu", "--repo", str(repo), "--build-dir", str(b))
    v = verdict_json(p.stdout)
    check("rc==1", p.returncode == 1, f"rc={p.returncode}")
    check("tests FAIL names uka-bad-test",
          v and "uka-bad-test" in v["checks"]["tests"]["detail"], str(v))
    check("verdict line present", "UKA-CHECK: FAIL" in p.stdout)


def test_hygiene(tmp: Path) -> None:
    print("== test 4: hygiene checks ==")
    tmp = tmp / "t4"
    tmp.mkdir()
    b = tmp / "build"
    b.mkdir()
    make_stub(b / "uka-ok-test")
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
    check("trailing ws -> diff-check FAIL",
          p2.returncode == 1
          and v2["checks"]["diff-check"]["status"] == "FAIL",
          f"rc={p2.returncode} {v2}")
    git(repo, "checkout", "--", "hello.txt")


def run_full(tmp: Path, repo: Path, build: Path, mock: Path,
             *extra: str) -> subprocess.CompletedProcess:
    return run_gate("--full", "--repo", str(repo), "--build-dir", str(build),
                    "--bin", str(mock), "--model", "/fake/model",
                    "--out", str(tmp / "out"), *extra)


def test_baseline(tmp: Path) -> None:
    print("== test 5: baseline write / compare / mismatch ==")
    tmp = tmp / "t5"
    tmp.mkdir()
    b = tmp / "build"
    b.mkdir()
    make_stub(b / "uka-ok-test")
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
    check("write mode parity SKIP",
          v and v["checks"]["parity"]["status"] == "SKIP", str(v))
    check("determinism PASS on write run",
          v["checks"]["determinism"]["status"] == "PASS", str(v))

    (tmp / "out").rename(tmp / "out2")
    p2 = run_full(tmp, repo, b, mock,
                  "--baseline", str(base),
                  "--prompts", "P1", "P2", "--n-tokens", "192", "--reps", "2")
    v2 = verdict_json(p2.stdout)
    check("compare rc==0", p2.returncode == 0,
          f"rc={p2.returncode}\n{p2.stdout[-600:]}")
    check("parity PASS vs baseline",
          v2 and v2["checks"]["parity"]["status"] == "PASS", str(v2))

    (tmp / "out").rename(tmp / "out3")
    p3 = run_full(tmp, repo, b, mock,
                  "--baseline", str(base), "--env", "UKA_MOCK_MUTATE=1",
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


def test_determinism(tmp: Path) -> None:
    print("== test 6: spec steps/accepted wobble -> NON-DETERMINISTIC ==")
    tmp = tmp / "t6"
    tmp.mkdir()
    b = tmp / "build"
    b.mkdir()
    make_stub(b / "uka-ok-test")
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


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="uka_check_test_") as td:
        tmp = Path(td)
        test_discovery(tmp)
        test_cpu_fail(tmp)
        test_hygiene(tmp)
        test_baseline(tmp)
        test_determinism(tmp)
    print(f"\n{PASS_COUNT} passed, {FAIL_COUNT} failed")
    return 1 if FAIL_COUNT else 0


if __name__ == "__main__":
    sys.exit(main())
