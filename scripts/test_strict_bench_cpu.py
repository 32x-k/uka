#!/usr/bin/env python3
"""CPU test for scripts/uka_strict_bench.py using a mock uka binary.

Standard library only. A tiny fake `uka` reproduces the real binary's
stdout contract (generated text + "=== Uka Stats ===" footer with
Prefill/Decode/spec/off-spine lines) and is steered by UKA_MOCK_* env vars:

  UKA_MOCK_MUTATE      flip one byte of the generated text (parity fail)
  UKA_MOCK_NONDET      vary steps/accepted per rep (determinism fail)
  UKA_MOCK_STATE_FILE  counter file used to detect the rep index
  UKA_MOCK_EARLY=N     emit only N tokens (early-EOS full_len fail)
  UKA_MOCK_ENV_DUMP    append received UKA_* env vars to this file

Scenarios:
  1. happy path  identical deterministic 192-tok output across configs
                 -> overall PASS + Markdown/JSON/JSONL artifacts; also
                 verifies UKA_PROF is stripped and forced env reaches runs
  2. parity      1-byte output difference -> PARITY FAIL + diff position
  3. determinism steps/accepted wobble across reps -> NON-DETERMINISTIC
  4. early EOS   47 tok instead of 192 -> FULL_LEN FAIL
  5. gpu-run     --gpu-run all --dry-run -> command wrapping check
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
HARNESS = SCRIPTS / "uka_strict_bench.py"

MOCK_UKA = r'''#!/usr/bin/env python3
import hashlib, os, sys

def argval(*flags):
    for i, a in enumerate(sys.argv):
        if a in flags and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
    return None

prompt = argval("--prompt", "-p") or ""
n = int(argval("--max-tokens", "-n") or 64)
h = int.from_bytes(hashlib.sha256(prompt.encode()).digest()[:8], "big")
pieces = [f"w{(h + i * 2654435761) % 997}" for i in range(n)]

early = os.environ.get("UKA_MOCK_EARLY")
gen = min(n, int(early)) if early else n
text = " ".join(pieces[:gen])
if os.environ.get("UKA_MOCK_MUTATE"):
    b = bytearray(text.encode())
    b[10] = ord("X")
    text = bytes(b).decode()
if os.environ.get("UKA_MOCK_SPEC_MUT") and any(
        f in sys.argv for f in
        ("--dflash2", "--mtp", "--suffix-draft", "--exl3", "--tree-spec")):
    b = bytearray(text.encode())
    b[12] = ord("S")
    text = bytes(b).decode()

state_file = os.environ.get("UKA_MOCK_STATE_FILE")
rep = 0
if state_file:
    try:
        rep = int(open(state_file).read().strip() or "0")
    except Exception:
        rep = 0
    with open(state_file, "w") as f:
        f.write(str(rep + 1))
nondet = bool(os.environ.get("UKA_MOCK_NONDET"))

dump = os.environ.get("UKA_MOCK_ENV_DUMP")
if dump:
    uka_vars = sorted(f"{k}={v}" for k, v in os.environ.items()
                      if k.startswith("UKA_") and not k.startswith("UKA_MOCK"))
    with open(dump, "a") as f:
        f.write("|".join(uka_vars) + "\n")

has_spec = ("--dflash2" in sys.argv or "--mtp" in sys.argv
            or "--suffix-draft" in sys.argv or "--exl3" in sys.argv)
steps = drafts = acc = 0
if has_spec:
    steps = max(1, gen // 4)
    drafts = steps * 7
    acc = gen - steps
    if nondet:
        steps += rep % 2
        drafts += rep % 2
        acc += rep % 2

cfg_key = "|".join(sorted(f"{k}={v}" for k, v in os.environ.items()
                          if k.startswith("UKA_")
                          and not k.startswith("UKA_MOCK")))
tps = 40.0 + int.from_bytes(
    hashlib.sha256(cfg_key.encode()).digest()[:4], "big") % 20
dec_s = max(0.001, gen / tps)

sys.stderr.write("[uka-mock] Loaded in 0.01 s\n")
sys.stdout.write(text)
sys.stdout.write("\n\n=== Uka Stats ===\n")
sys.stdout.write("Prefill: 32 tok in 0.016 s (2000.00 tok/s)\n")
sys.stdout.write(
    f"Decode : {gen} tok in {dec_s:.3f} s ({gen / dec_s:.2f} tok/s)\n")
if has_spec:
    tree = "--tree-spec" in sys.argv or os.environ.get("UKA_TREE_SPEC")
    tag = "DForkTree" if tree else "DFlash2"
    pct = 100.0 * acc / max(1, drafts)
    avg = (acc + steps) / max(1, steps)
    sys.stdout.write(
        f"{tag}: {steps} steps, accepted {acc}/{drafts} drafts "
        f"({pct:.1f}%), avg {avg:.2f} tok/step\n")
    if tree:
        off = acc // 5
        sys.stdout.write(
            f"DForkTree off-spine: {off}/{acc} accepted draft tokens "
            f"reached via non-first-child forks "
            f"({100.0 * off / max(1, acc):.1f}%)\n")
sys.exit(0)
'''


def make_mock(tmp: Path) -> Path:
    mock = tmp / "uka_mock"
    mock.write_text(MOCK_UKA, encoding="utf-8")
    mock.chmod(0o755)
    return mock


def run_harness(mock: Path, out: Path, *extra: str,
                env_extra: dict | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    cmd = [sys.executable, str(HARNESS),
           "--bin", str(mock), "--model", "/fake/model",
           "--out", str(out)] + list(extra)
    return subprocess.run(cmd, env=env, capture_output=True, text=True)


def load_report(out: Path) -> dict:
    return json.loads((out / "report.json").read_text(encoding="utf-8"))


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


def test_happy(tmp: Path) -> None:
    print("== test 1: happy path (parity + determinism + full_len + env) ==")
    mock = make_mock(tmp)
    dump = tmp / "env_dump.txt"
    out = tmp / "out1"
    p = run_harness(
        mock, out,
        "--configs", "linear", "linear_bandit", "tree_n8", "expert_aware",
        "--dflash2-dir", "/fake/dflash2",
        "--prompts", "P1", "P2",
        "--n-tokens", "192", "--reps", "3",
        "--common-args", "--kv-int8 --hot-uniform",
        "--env", f"UKA_MOCK_ENV_DUMP={dump}",
        "--env", "UKA_PIN_CHUNKS=4",
        env_extra={"UKA_PROF": "1", "UKA_COLD_PRUNE": "0.5"})
    check("rc==0", p.returncode == 0,
          f"rc={p.returncode}\n{p.stdout[-800:]}\n{p.stderr[-800:]}")
    rep = load_report(out)
    check("overall PASS", rep["overall"] == "PASS")
    g = rep["gates"]["P1"]
    check("baseline parity", g["linear"]["parity"][0] == "BASELINE")
    for c in ("linear_bandit", "tree_n8", "expert_aware"):
        check(f"{c} parity PASS", g[c]["parity"][0] == "PASS")
        check(f"{c} determinism PASS", g[c]["determinism"][0] == "PASS")
        check(f"{c} full_len PASS", g[c]["full_len"][0] == "PASS")
    runs = [r for r in rep["runs"]
            if r["prompt"] == "P1" and r["config"] == "tree_n8"]
    check("tree_n8 decode_tps parsed",
          all(r["decode_tps"] and r["decode_tps"] > 0 for r in runs))
    check("tree_n8 offspine parsed",
          all(r["offspine_pct"] is not None for r in runs))
    check("tree_n8 192 tok", all(r["decode_tok"] == 192 for r in runs))
    check("env gate PASS", rep["env_gate"]["status"] == "PASS")
    check("stripped recorded",
          "UKA_PROF" in rep["meta"]["stripped_inherited_env"]
          and "UKA_COLD_PRUNE" in rep["meta"]["stripped_inherited_env"])
    dl = [l for l in dump.read_text().splitlines() if l]
    check("env dump written", len(dl) == 2 * 4 * 3, f"{len(dl)} lines")
    check("UKA_PROF stripped from children",
          all("UKA_PROF" not in l for l in dl))
    check("UKA_COLD_PRUNE stripped",
          all("UKA_COLD_PRUNE" not in l for l in dl))
    check("forced env present",
          all("UKA_PIN_CHUNKS=4" in l for l in dl))
    check("report.md exists", (out / "report.md").exists())
    check("runs.jsonl rows",
          len((out / "runs.jsonl").read_text().splitlines()) == 24)


def test_parity(tmp: Path) -> None:
    print("== test 2: parity mismatch detection ==")
    mock = make_mock(tmp)
    out = tmp / "out2"
    pf = tmp / "prompts.txt"
    pf.write_text("# comment\nL1\tこんにちは、自己紹介をしてください。\n"
                  "plain prompt line two\n", encoding="utf-8")
    p = run_harness(
        mock, out,
        "--configs", "linear",
        "--config", "mutant | UKA_MOCK_MUTATE=1 | --dflash2 /fake",
        "--prompts-file", str(pf),
        "--n-tokens", "192", "--reps", "3")
    check("rc==1", p.returncode == 1, f"rc={p.returncode}")
    rep = load_report(out)
    check("overall FAIL", rep["overall"] == "FAIL")
    check("mutant parity FAIL",
          rep["gates"]["L1"]["mutant"]["parity"][0] == "FAIL")
    check("mutant determinism still PASS",
          rep["gates"]["L1"]["mutant"]["determinism"][0] == "PASS")
    md = (out / "report.md").read_text(encoding="utf-8")
    check("diff position reported", "first diff byte" in md)


def test_determinism(tmp: Path) -> None:
    print("== test 3: --temp 0 non-determinism detection ==")
    mock = make_mock(tmp)
    out = tmp / "out3"
    state = tmp / "state.txt"
    p = run_harness(
        mock, out,
        "--configs", "linear",
        "--config",
        f"wobble | UKA_MOCK_NONDET=1 UKA_MOCK_STATE_FILE={state} | "
        "--dflash2 /fake",
        "--prompts", "P1", "--n-tokens", "192", "--reps", "3")
    check("rc==1", p.returncode == 1, f"rc={p.returncode}")
    rep = load_report(out)
    g = rep["gates"]["P1"]["wobble"]
    check("NON-DETERMINISTIC", g["determinism"][0] == "NON-DETERMINISTIC",
          str(g))
    check("wobble parity still PASS", g["parity"][0] == "PASS")


def test_early_eos(tmp: Path) -> None:
    print("== test 4: early EOS disqualification ==")
    mock = make_mock(tmp)
    out = tmp / "out4"
    p = run_harness(
        mock, out,
        "--configs", "linear",
        "--config", "quitter | UKA_MOCK_EARLY=47 | --dflash2 /fake",
        "--prompts", "P1", "--n-tokens", "192", "--reps", "2")
    check("rc==1", p.returncode == 1, f"rc={p.returncode}")
    rep = load_report(out)
    g = rep["gates"]["P1"]["quitter"]
    check("FULL_LEN FAIL", g["full_len"][0] == "FAIL", str(g))
    check("early_eos flagged",
          all(r["early_eos"] for r in rep["runs"]
              if r["config"] == "quitter"))
    check("linear unaffected",
          rep["gates"]["P1"]["linear"]["full_len"][0] == "PASS")


def test_gpu_run(tmp: Path) -> None:
    print("== test 5: --gpu-run all dry-run command assembly ==")
    mock = make_mock(tmp)
    out = tmp / "out5"
    p = run_harness(
        mock, out,
        "--configs", "linear", "linear_bandit",
        "--dflash2-dir", "/fake/dflash2",
        "--prompts", "P1", "--n-tokens", "192", "--reps", "2",
        "--gpu-run", "all", "--dry-run")
    check("rc==0", p.returncode == 0, f"rc={p.returncode} {p.stderr[-400:]}")
    check("gpu-run all -- wrapper",
          "gpu-run all --" in p.stdout, p.stdout[-400:])
    check("UKA_BANDIT_SPEC=1 shown", "UKA_BANDIT_SPEC=1" in p.stdout)
    check("no artifacts in dry-run", not (out / "report.json").exists())


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="strict_bench_test_") as td:
        tmp = Path(td)
        test_happy(tmp)
        test_parity(tmp)
        test_determinism(tmp)
        test_early_eos(tmp)
        test_gpu_run(tmp)
    print(f"\n{PASS_COUNT} passed, {FAIL_COUNT} failed")
    return 1 if FAIL_COUNT else 0


if __name__ == "__main__":
    sys.exit(main())
