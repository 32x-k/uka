#!/usr/bin/env python3
"""CPU tests for the DFly2 Colab kit (no GPU, no Google services).

  1. sync      notebooks/dfly2_colab.ipynb == make_dfly2_colab_notebook.render()
  2. bundle    synthetic export -> dfly2_colab_bundle.py: manifest written last,
               SHA-256s match, only training files shipped (prompt files stay
               home), code archive holds scripts/ at the pinned commit
  3. refusals  missing shared_head / missing export -> non-zero, no manifest
  4. notebook  every code cell executed with LOCAL_TEST=True against the
               bundle: verify+extract, smoke, train stopped by MAX_HOURS
               (exit 85), re-run resumes and finishes (exit 0), metrics,
               newest valid generation; re-run skips re-verification;
               a second VM claiming the run is refused; RUN_NAME reuse with
               a different export is refused

Run with an interpreter that has torch + numpy (e.g. the dfly2 venv):
    python scripts/test_dfly2_colab_cpu.py
"""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import make_dfly2_colab_notebook as mk  # noqa: E402
from test_dfly2_train_cpu import DOC_LENS, write_export  # noqa: E402

PASS = 0
FAIL = 0
TEACHER = {"export_mode": "serve", "uka": "uka", "model": "/m", "exl3": "/e",
           "kv_int8": True, "gen_tokens": 8, "max_seq": 4096,
           "sampling": {"temp": 0.0}}


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name}  {detail}")


def make_export(root: Path, **kw) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    return write_export(root, **kw)


def run_bundle(*argv: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPTS / "dfly2_colab_bundle.py"),
                           *argv], capture_output=True, text=True)


def test_sync() -> None:
    print("== 1. notebook in sync with generator ==")
    nb = SCRIPTS.parent / "notebooks" / "dfly2_colab.ipynb"
    check("notebook exists", nb.is_file())
    check("notebook == render()", nb.is_file()
          and nb.read_text(encoding="utf-8") == mk.render(),
          "run scripts/make_dfly2_colab_notebook.py")
    doc = json.loads(mk.render())
    srcs = ["".join(c["source"]) for c in doc["cells"] if c["cell_type"] == "code"]
    check("no IPython magics in code cells",
          not any(l.lstrip().startswith(("%", "!"))
                  for s in srcs for l in s.splitlines()))


def test_bundle(tmp: Path) -> Path:
    print("== 2. bundle ==")
    exp = make_export(tmp / "train",
                      prompt_lens=[d // 2 for d in DOC_LENS], teacher=TEACHER)
    (exp / "prompts").mkdir()
    (exp / "prompts" / "d0.txt").write_text("private prompt\n")
    (exp / "export_manifest.jsonl").write_text("{}\n")
    val = make_export(tmp / "val", prompt_lens=[d // 2 for d in DOC_LENS],
                      teacher=TEACHER)
    out = tmp / "bundle"
    p = run_bundle("--export-dir", str(exp), "--val-export-dir", str(val),
                   "--out", str(out))
    check("bundle rc==0", p.returncode == 0, p.stderr[-800:])
    man = json.loads((out / "bundle_manifest.json").read_text())
    check("manifest format", man["format"] == "dfly2-colab-bundle/v1")
    head = subprocess.run(["git", "-C", str(SCRIPTS.parent), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    check("commit pinned to HEAD", man["commit"] == head, man["commit"])
    import hashlib
    ok = all(hashlib.sha256((out / n).read_bytes()).hexdigest() == i["sha256"]
             and (out / n).stat().st_size == i["size"]
             for n, i in man["files"].items())
    check("sha256 + size of every file", ok)
    with tarfile.open(out / "export.tar") as tf:
        names = tf.getnames()
    check("export.tar has shards+meta+head+log",
          {"export/meta.json", "export/shared_head.safetensors",
           "export/corpus_export_log.jsonl"} <= set(names)
          and any(n.endswith(".bin") for n in names), str(names))
    check("prompt files / manifest NOT shipped",
          not any("prompts" in n or "export_manifest" in n for n in names),
          str(names))
    with tarfile.open(out / man["code_archive"]) as tf:
        cnames = tf.getnames()
    check("code archive holds pinned scripts/",
          "code/scripts/dfly2_train.py" in cnames
          and not any(n.startswith("code/src") for n in cnames))
    check("summary records", man["exports"]["export"]["records"] == sum(DOC_LENS),
          str(man["exports"]["export"]))
    check("val_export included", "val_export.tar" in man["files"])
    return out


def test_refusals(tmp: Path) -> None:
    print("== 3. refusals ==")
    nohead = make_export(tmp / "nohead", with_head=False, teacher=TEACHER)
    out = tmp / "bundle_nohead"
    p = run_bundle("--export-dir", str(nohead), "--out", str(out))
    check("missing shared_head -> rc!=0", p.returncode != 0)
    check("missing shared_head -> no manifest",
          not (out / "bundle_manifest.json").exists())
    check("message names shared_head", "shared_head" in p.stderr, p.stderr[-300:])
    p = run_bundle("--export-dir", str(tmp / "nope"), "--out", str(tmp / "b2"))
    check("missing export dir -> rc!=0", p.returncode != 0)


def notebook_cells() -> list[str]:
    doc = json.loads(mk.render())
    return ["".join(c["source"]) for c in doc["cells"] if c["cell_type"] == "code"]


def run_cells(cells: list[str], ns: dict, overrides: dict, upto: int | None = None
              ) -> tuple[str, BaseException | None]:
    """exec cell 0 (config), apply overrides, then the remaining cells."""
    buf = io.StringIO()
    err = None
    with contextlib.redirect_stdout(buf):
        try:
            for i, src in enumerate(cells[:upto]):
                exec(compile(src, f"<cell {i}>", "exec"), ns)
                if i == 0:
                    ns.update(overrides)
        except BaseException as e:          # noqa: BLE001  (SystemExit too)
            err = e
    return buf.getvalue(), err


def test_notebook(tmp: Path, bundle: Path) -> None:
    print("== 4. notebook cells under LOCAL_TEST ==")
    cells = notebook_cells()
    base = {
        "BUNDLE_DIR": str(bundle), "RUNS_DIR": str(tmp / "runs"),
        "WORK_DIR": str(tmp / "work"), "RUN_NAME": "t1", "LOCAL_TEST": True,
        "SMOKE_STEPS": 3, "EXTRA_ARGS": ["--tiny"],
        "TRAIN_ARGS": ["--stage", "custom", "--max-tokens", "100000",
                       "--max-steps", "12", "--global-batch-size", "8",
                       "--loss", "ce", "--pos-weighting", "dpace",
                       "--lr", "2e-3", "--warmup", "4", "--ckpt-every", "6",
                       "--log-every", "1", "--val-samples", "4"],
    }
    # first pass: MAX_HOURS ~0 -> stop file touched -> trainer saves + exits 85
    ns: dict = {}
    out, err = run_cells(cells, ns, dict(base, MAX_HOURS=1e-9))
    check("cells ran (stop path)", err is None, f"{err!r}\n{out[-1500:]}")
    check("sha verified + extracted", "OK (" in out and "展開しました" in out, out[:800])
    check("smoke passed", "OK: step 3" in out, out[-1500:])
    check("anchor-region auto -> generated", "--anchor-region generated" in out)
    check("teacher pinned + expect", "--require-teacher-meta" in out
          and "--expect-teacher kv_int8=true" in out)
    check("MAX_HOURS stop -> saved+85", "保存して止まりました" in out, out[-1500:])
    run_dir = tmp / "runs" / "t1"
    gens1 = sorted(p.name for p in run_dir.glob("gen_*"))
    check("generation written on Drive dir", len(gens1) >= 1, str(gens1))

    # second pass: resumes, finishes, skips re-verification
    ns = {}
    out, err = run_cells(cells, ns, dict(base, MAX_HOURS=10.0))
    check("cells ran (resume path)", err is None, f"{err!r}\n{out[-1500:]}")
    check("re-run skips verify", "展開済み" in out)
    check("resumed", "再開します" in out and "--resume" in out)
    check("finished rc 0", "学習が終わりました" in out, out[-1500:])
    rows = [json.loads(l) for l in (run_dir / "metrics.jsonl").read_text().splitlines()
            if l.strip()]
    check("reached max-steps 12", rows and rows[-1]["step"] == 12,
          str(rows[-1] if rows else None))
    check("newest valid generation reported", "最新の有効な世代: gen_" in out)

    # another VM claiming the same run within 15 min is refused
    (run_dir / "WRITER.json").write_text(json.dumps({"host": "other-vm"}))
    ns = {}
    out, err = run_cells(cells, ns, dict(base, MAX_HOURS=10.0), upto=7)
    check("second writer refused", isinstance(err, SystemExit)
          and "ほかの VM" in str(err), repr(err))
    (run_dir / "WRITER.json").unlink()

    # reusing RUN_NAME with a different export is refused
    info = json.loads((run_dir / "run_info.json").read_text())
    info["export_sha256"] = "0" * 64
    (run_dir / "run_info.json").write_text(json.dumps(info))
    ns = {}
    out, err = run_cells(cells, ns, dict(base, MAX_HOURS=10.0), upto=7)
    check("RUN_NAME reuse with other export refused",
          isinstance(err, SystemExit) and "RUN_NAME" in str(err), repr(err))


def main() -> int:
    test_sync()
    with tempfile.TemporaryDirectory(prefix="dfly2_colab_test_") as td:
        tmp = Path(td)
        bundle = test_bundle(tmp)
        test_refusals(tmp)
        t0 = time.time()
        test_notebook(tmp, bundle)
        print(f"  (notebook section {time.time() - t0:.0f} s)")
    print(f"\n{PASS} passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
