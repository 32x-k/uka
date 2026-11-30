#!/usr/bin/env python3
"""Generate notebooks/dfly2_colab.ipynb (the DFly2 Colab training notebook).

The notebook is operated by a human in Google Colab; nothing here talks to
Google.  Edit the cells below and re-run this script; never hand-edit the
.ipynb (scripts/test_dfly2_colab_cpu.py checks the two stay in sync).

Code cells are plain Python (no IPython magics) so the CPU test can execute
them outside Colab with LOCAL_TEST = True.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "notebooks" / "dfly2_colab.ipynb"

CELLS: list[tuple[str, str]] = []


def md(text: str) -> None:
    CELLS.append(("markdown", text.strip("\n")))


def code(text: str) -> None:
    CELLS.append(("code", text.strip("\n")))


md("""
# DFly2 学習（Google Colab）

手元で作った bundle（`scripts/dfly2_colab_bundle.py` の出力）を Google Drive に置き、上から順に実行します。

- **1. 設定** だけ書き換えます。
- 学習が途中で切れたら（時間切れ・切断）、**7. 学習** をもう一度実行すると、Drive の最新のチェックポイントから続きます。
- 途中で止めたいときは、Drive の `runs/<RUN_NAME>/STOP` という空のファイルを作ります（スマホからでも可）。次の区切りで保存して止まります。
- 終わったら **9. 片付け** で、ランタイムを止めてください（止めないと CU を使い続けます）。
""")

md("## 1. 設定")
code('''
# === ここだけ書き換える ===
BUNDLE_DIR = "/content/drive/MyDrive/dfly2/bundle"   # アップロードした bundle フォルダー
RUNS_DIR   = "/content/drive/MyDrive/dfly2/runs"     # チェックポイントと記録（Drive に残る）
RUN_NAME   = "s0_run1"                               # 学習ごとに名前を変える
WORK_DIR   = "/content/dfly2_work"                   # VM のローカルディスク（消えてよい）

MAX_HOURS   = 3.0     # この時間で自動的に保存して止める（CU の使いすぎ防止）
SMOKE_STEPS = 20      # 6. の小さな確認のステップ数

TRAIN_ARGS = [
    "--stage", "custom", "--max-tokens", "1000000",
    "--global-batch-size", "32", "--auto-microbatch",
    "--loss", "ce", "--pos-weighting", "dpace",
    "--lr", "6e-4", "--warmup", "200",
    "--ckpt-every", "200", "--log-every", "10",
]
ANCHOR_REGION   = "auto"   # auto = 書き出しの記録があれば generated、無ければ all
REQUIRE_TEACHER = True     # 教師の設定が記録されていない書き出しでは学習しない
EXPECT_TEACHER  = ["kv_int8=true"]   # 本番と同じ教師の設定か確かめる（KEY=VALUE）

EXTRA_ARGS      = []       # テスト用（例: ["--tiny"]）
LOCAL_TEST      = False    # Colab 以外で試すとき True（Drive をつながない）
RELEASE_RUNTIME = False    # 9. で VM を手放すなら True
''')

md("## 2. GPU の確認と補助関数")
code('''
import hashlib, json, os, shutil, socket, subprocess, sys, tarfile, time
from pathlib import Path

import torch

if torch.cuda.is_available():
    DEVICE = "cuda"
    GPU_NAME = torch.cuda.get_device_name(0)
    GPU_GB = torch.cuda.get_device_properties(0).total_memory / 2**30
    DTYPE = "bf16" if torch.cuda.is_bf16_supported() else "fp16"   # T4 は fp16
    print(f"GPU: {GPU_NAME} ({GPU_GB:.1f} GiB), dtype={DTYPE}, torch {torch.__version__}")
else:
    DEVICE, GPU_NAME, DTYPE = "cpu", "cpu", "fp32"
    if not LOCAL_TEST:
        raise SystemExit("GPU が割り当てられていません。「ランタイム → ランタイムのタイプを変更」で GPU を選んでください。")
    print("LOCAL_TEST: CPU で実行します")


def sha256_file(path, chunk=8 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def run_streamed(argv, stop_file=None, max_hours=None, heartbeat=None):
    """Run a command, print its output live, and touch stop_file after
    max_hours so the trainer saves and exits 85 at the next step.  The
    deadline and the heartbeat run on a timer thread, so they fire even
    while the trainer prints nothing."""
    import threading
    print("$ " + " ".join(argv), flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")   # live output through the pipe
    p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1, env=env)
    done = threading.Event()

    def watcher():
        deadline = time.time() + max_hours * 3600 if (stop_file and max_hours) else None
        while not done.wait(1.0 if deadline else 60.0):
            if heartbeat:
                heartbeat()
            if deadline and time.time() >= deadline:
                Path(stop_file).touch()
                print(f"\\n[notebook] MAX_HOURS={max_hours} に達したので、保存して止めます", flush=True)
                deadline = None

    t = threading.Thread(target=watcher, daemon=True)
    t.start()
    try:
        for line in p.stdout:
            print(line, end="", flush=True)
        return p.wait()
    finally:
        done.set()
        t.join(timeout=5)
''')

md("## 3. Google Drive をつなぐ")
code('''
if not LOCAL_TEST:
    from google.colab import drive
    drive.mount("/content/drive")
print("bundle:", BUNDLE_DIR, "exists" if Path(BUNDLE_DIR).is_dir() else "NOT FOUND")
''')

md("## 4. bundle の検査と展開\n\nDrive 上の各ファイルの SHA-256 を確かめてから、VM のローカルディスクに展開します。同じ VM で再実行したときは、検査済みの印があれば飛ばします。")
code('''
bundle = Path(BUNDLE_DIR)
manifest_path = bundle / "bundle_manifest.json"
if not manifest_path.is_file():
    raise SystemExit(f"{manifest_path} がありません（アップロードが途中か、場所が違います）")
MANIFEST = json.loads(manifest_path.read_text(encoding="utf-8"))
if MANIFEST.get("format") != "dfly2-colab-bundle/v1":
    raise SystemExit(f"bundle の形式が違います: {MANIFEST.get('format')}")
COMMIT = MANIFEST["commit"]
print(f"commit {COMMIT[:12]}: {MANIFEST.get('commit_subject')}")
for role, s in MANIFEST.get("exports", {}).items():
    print(f"  {role}: {s['records']:,} records, {s['bytes'] / 1e9:.2f} GB, "
          f"shared_head={s['has_shared_head']}, export_log={s['has_export_log']}")

work = Path(WORK_DIR)
work.mkdir(parents=True, exist_ok=True)
stamp = work / (".extracted_" + hashlib.sha256(
    manifest_path.read_bytes()).hexdigest()[:16])

if stamp.exists():
    print("展開済み（検査も済み）なので飛ばします")
else:
    need = sum(v["size"] for v in MANIFEST["files"].values()) * 1.1
    free = shutil.disk_usage(work).free
    if free < need:
        raise SystemExit(f"VM のディスクが足りません: 空き {free / 1e9:.1f} GB < 必要 {need / 1e9:.1f} GB")
    for name, info in MANIFEST["files"].items():
        src = bundle / name
        if not src.is_file():
            raise SystemExit(f"{src} がありません")
        if src.stat().st_size != info["size"]:
            raise SystemExit(f"{name}: 大きさが違います（アップロードが途中かもしれません）")
        t0 = time.time()
        got = sha256_file(src)
        if got != info["sha256"]:
            raise SystemExit(f"{name}: SHA-256 が一致しません（壊れているか、別の版です）")
        print(f"  {name}: OK ({info['size'] / 1e9:.2f} GB, {time.time() - t0:.0f} s)", flush=True)
    for old in work.glob(".extracted_*"):
        old.unlink()
    for sub in ("code", "export", "val_export"):
        if (work / sub).exists():
            shutil.rmtree(work / sub)
    for name in MANIFEST["files"]:
        with tarfile.open(bundle / name) as tf:
            try:
                tf.extractall(work, filter="data")
            except TypeError:           # Python < 3.12
                tf.extractall(work)
        print(f"  {name}: 展開しました", flush=True)
    stamp.touch()

CODE_DIR = work / "code" / "scripts"
EXPORT_DIR = work / "export"
VAL_DIR = work / "val_export" if (work / "val_export").is_dir() else None
print("code:", CODE_DIR, "| export:", EXPORT_DIR, "| val:", VAL_DIR)
''')

md("## 5. 依存の確認")
code('''
import numpy
sys.path.insert(0, str(CODE_DIR))
import dfly2_train  # noqa: E402  (imports the shard reader and the student too)
print(f"python {sys.version.split()[0]}, torch {torch.__version__}, numpy {numpy.__version__}")
print("dfly2_train:", dfly2_train.__file__)


def train_argv(save_dir, extra=()):
    argv = [sys.executable, str(CODE_DIR / "dfly2_train.py"),
            "--export-dir", str(EXPORT_DIR), "--save-dir", str(save_dir),
            "--device", DEVICE, "--dtype", DTYPE]
    if VAL_DIR is not None:
        argv += ["--val-export-dir", str(VAL_DIR)]
    region = ANCHOR_REGION
    if region == "auto":
        region = "generated" if (EXPORT_DIR / "corpus_export_log.jsonl").is_file() else "all"
    argv += ["--anchor-region", region]
    if REQUIRE_TEACHER:
        argv += ["--require-teacher-meta"]
    for kv in EXPECT_TEACHER:
        argv += ["--expect-teacher", kv]
    return argv + list(TRAIN_ARGS) + list(EXTRA_ARGS) + list(extra)
''')

md("## 6. 小さな確認\n\n数ステップだけ回して、教師の出力層の照合・メモリー・速さを確かめます。ここが通らなければ 7. に進まないでください。")
code('''
smoke_dir = work / "smoke"
if smoke_dir.exists():
    shutil.rmtree(smoke_dir)
rc = run_streamed(train_argv(smoke_dir, ["--max-steps", str(SMOKE_STEPS)]))
if rc != 0:
    raise SystemExit(f"小さな確認が失敗しました（終了コード {rc}）。上の出力を確認してください")
last = [json.loads(l) for l in (smoke_dir / "metrics.jsonl").read_text().splitlines() if l.strip()][-1]
print(f"OK: step {last['step']} loss={last['loss']:.4f} sup_tok/s={last['sup_tok_s']} "
      f"micro={last.get('micro')} accum={last.get('accum')}")
''')

md("## 7. 学習\n\nチェックポイントは Drive の `RUNS_DIR/RUN_NAME/` に世代ごとに書きます。切れたら、このセルをもう一度実行すれば続きから再開します。")
code('''
RUN_DIR = Path(RUNS_DIR) / RUN_NAME
RUN_DIR.mkdir(parents=True, exist_ok=True)
STOP_FILE = RUN_DIR / "STOP"
info_path = RUN_DIR / "run_info.json"
writer_path = RUN_DIR / "WRITER.json"
me = {"host": socket.gethostname(), "pid": os.getpid(), "gpu": GPU_NAME,
      "started": time.strftime("%Y-%m-%dT%H:%M:%S")}

# 1 つの学習には書き手 1 つ: ほかの VM が 15 分以内に書いていれば止める
if writer_path.is_file():
    w = json.loads(writer_path.read_text())
    age = time.time() - writer_path.stat().st_mtime
    if w.get("host") != me["host"] and age < 15 * 60:
        raise SystemExit(f"ほかの VM（{w.get('host')}、{age / 60:.0f} 分前）がこの学習を書いています。"
                         "その VM を止めるか、15 分待ってください")
writer_path.write_text(json.dumps(me))

# 同じ学習の途中で、コードや教師データを差し替えない
if info_path.is_file():
    info = json.loads(info_path.read_text())
    if info["commit"] != COMMIT or info["export_sha256"] != MANIFEST["files"]["export.tar"]["sha256"]:
        raise SystemExit("この RUN_NAME は別のコードか別の書き出しで始めた学習です。RUN_NAME を変えてください")
else:
    info_path.write_text(json.dumps({
        "commit": COMMIT, "export_sha256": MANIFEST["files"]["export.tar"]["sha256"],
        "train_args": TRAIN_ARGS, "extra_args": EXTRA_ARGS, "created": me["started"]}, indent=2))

if STOP_FILE.exists():
    STOP_FILE.unlink()
    print("前回の STOP を消しました")

has_gen = any(p.name.startswith("gen_") for p in RUN_DIR.iterdir())
extra = ["--stop-file", str(STOP_FILE)] + (["--resume"] if has_gen else [])
print("再開します" if has_gen else "新しく始めます")
t0 = time.time()
rc = run_streamed(train_argv(RUN_DIR, extra), stop_file=STOP_FILE,
                  max_hours=MAX_HOURS, heartbeat=lambda: writer_path.touch())
hours = (time.time() - t0) / 3600
if rc == 0:
    print(f"学習が終わりました（{hours:.2f} 時間）")
elif rc == 85:
    print(f"保存して止まりました（{hours:.2f} 時間）。続けるには、このセルをもう一度実行します")
else:
    raise SystemExit(f"学習が失敗しました（終了コード {rc}、{hours:.2f} 時間）")
''')

md("## 8. 記録")
code('''
rows = [json.loads(l) for l in (RUN_DIR / "metrics.jsonl").read_text().splitlines() if l.strip()]
print(f"{len(rows)} 行。最後の 5 行:")
for r in rows[-5:]:
    vt = r.get("val_top1")
    print(f"  step {r['step']:>6} sup_tok {r['tokens']:>10,} loss {r['loss']:.4f} "
          f"val_loss {r.get('val_loss')} top1[0] {r['top1'][0]:.3f} "
          f"val_top1[0] {vt[0] if vt else None} sup_tok/s {r['sup_tok_s']}")
try:
    import matplotlib.pyplot as plt
    steps = [r["step"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    ax[0].plot(steps, [r["loss"] for r in rows], label="train")
    vs = [(r["step"], r["val_loss"]) for r in rows if r.get("val_loss") is not None]
    if vs:
        ax[0].plot(*zip(*vs), label="val")
    ax[0].set_title("loss"); ax[0].legend()
    ax[1].plot(steps, [sum(r["top1"]) / len(r["top1"]) for r in rows], label="train")
    vt = [(r["step"], sum(r["val_top1"]) / len(r["val_top1"])) for r in rows if r.get("val_top1")]
    if vt:
        ax[1].plot(*zip(*vt), label="val")
    ax[1].set_title("top1 agreement (mean over slots)"); ax[1].legend()
    plt.show()
except ImportError:
    pass
''')

md("## 9. 片付け\n\n最新のチェックポイントが壊れていないか確かめます。`RELEASE_RUNTIME = True` なら VM を手放します（CU の消費が止まります）。")
code('''
gen = dfly2_train.find_resume_generation(RUN_DIR, None)
print("最新の有効な世代:", gen.name)
print("手元に持ち帰るもの:", gen / "model.safetensors")
if RELEASE_RUNTIME and not LOCAL_TEST:
    from google.colab import runtime
    runtime.unassign()
else:
    print("終わったら、メニューの「ランタイム → ランタイムを接続解除して削除」で VM を止めてください")
''')


def build() -> dict:
    cells = []
    for kind, src in CELLS:
        lines = src.split("\n")
        source = [l + "\n" for l in lines[:-1]] + [lines[-1]]
        cell = {"cell_type": kind, "metadata": {}, "source": source}
        if kind == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        cells.append(cell)
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "L4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


def render() -> str:
    return json.dumps(build(), ensure_ascii=False, indent=1) + "\n"


def main() -> int:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(), encoding="utf-8")
    print(f"wrote {OUT} ({len(CELLS)} cells)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
