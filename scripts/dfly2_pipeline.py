#!/usr/bin/env python3
"""DFly2 local-distillation end-to-end pipeline driver (P3 -> P1 -> P2/P4).

Orchestrates, over a corpus JSONL built by scripts/dfly2_corpus_prep.py:

  export   P1 teacher export: one `uka -m MODEL -p TEXT -n GEN
           --export-dfly2 EXPORT_DIR` invocation per corpus document
           (append-only shards; corpus_export_log.jsonl tracks completed
           doc_ids so reruns resume). NOTE: uka reloads the model on every
           invocation, so model load dominates per-doc cost.
  verify   shard check: `dfly2_shard_reader.py --verify EXPORT_DIR` when a
           dfly2_test_manifest.json is present (test exports), otherwise a
           structural `--head` parse + shard/record count.
  train    P2/P4: `dfly2_train.py --export-dir EXPORT_DIR --save-dir SAVE_DIR
           --stage s0|s1 [--device DEV]`.
  eval     summarize SAVE_DIR/metrics.jsonl into SAVE_DIR/eval_summary.json.

`--dry-run` prints the full command plan, the estimated shard disk usage
(11.4 KiB per exported token, P3 estimate basis) and a rough time range,
without executing anything.

`--gpu-run {r9700,igpu,all}` wraps GPU-touching commands (uka export, training)
as `gpu-run TARGET -- <cmd>`; CPU steps (verify, eval) are never wrapped.

Example (S0, dry-run only, no GPU):
    python3 scripts/dfly2_pipeline.py \
        --corpus corpus_out/corpus_train_s0.jsonl \
        --export-dir run/export --save-dir run/ckpt --stage s0 \
        --model /path/to/model --dry-run
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
READER = SCRIPTS / "dfly2_shard_reader.py"
TRAIN = SCRIPTS / "dfly2_train.py"

STAGE_TOKENS = {"s0": 10_000, "s1": 100_000}
# P3 disk-estimate basis: ~11.4 KiB of shard bytes per exported token.
DISK_BYTES_PER_TOKEN = int(11.4 * 1024)
CHAT_OVERHEAD_TOKENS = 8          # <|im_start|>user\n ... wrapper (approx)

# rough planning ranges (heuristics, not guarantees)
LOAD_S = (60.0, 240.0)            # uka model load per invocation
PREFILL_TOK_S = (2_000.0, 8_000.0)
DECODE_TOK_S = (50.0, 150.0)
TRAIN_TOK_S = (500.0, 3_000.0)


def load_corpus(path: Path) -> list[dict]:
    docs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        text = obj.get("text") or obj.get("prompt")
        if not isinstance(text, str) or not text:
            continue
        docs.append(obj)
    return docs


def gpu_wrap(cmd: list[str], args) -> list[str]:
    return ["gpu-run", args.gpu_run, "--"] + cmd if args.gpu_run else cmd


def export_cmd(doc_text: str, args) -> list[str]:
    cmd = [args.uka, "-m", args.model, "-p", doc_text,
           "-n", str(args.gen_tokens), "--max-seq", str(args.max_seq),
           "--export-dfly2", args.export_dir]
    if args.uka_extra:
        cmd += shlex.split(args.uka_extra)
    return gpu_wrap(cmd, args)


def verify_cmd(args) -> list[str]:
    export_dir = Path(args.export_dir)
    if (export_dir / "dfly2_test_manifest.json").exists():
        return [sys.executable, str(READER), "--verify", args.export_dir]
    return [sys.executable, str(READER), "--head", args.export_dir, "2"]


def train_cmd(args) -> list[str]:
    cmd = [sys.executable, str(TRAIN),
           "--export-dir", args.export_dir, "--save-dir", args.save_dir,
           "--stage", args.stage, "--device", args.device,
           "--seed", str(args.seed)]
    if args.train_extra:
        cmd += shlex.split(args.train_extra)
    return gpu_wrap(cmd, args)


def estimate(docs: list[dict], args) -> dict:
    prompt_toks = sum(int(d.get("approx_tokens") or len(d["text"]) // 4)
                      + CHAT_OVERHEAD_TOKENS for d in docs)
    gen_toks = args.gen_tokens * len(docs)
    total = prompt_toks + gen_toks
    load = (LOAD_S[0] * len(docs), LOAD_S[1] * len(docs))
    pf = (prompt_toks / PREFILL_TOK_S[1], prompt_toks / PREFILL_TOK_S[0])
    dec = (gen_toks / DECODE_TOK_S[1], gen_toks / DECODE_TOK_S[0])
    stage_toks = STAGE_TOKENS[args.stage]
    tr = (stage_toks / TRAIN_TOK_S[1], stage_toks / TRAIN_TOK_S[0])
    return {"docs": len(docs), "prompt_tokens": prompt_toks,
            "gen_tokens": gen_toks, "export_tokens": total,
            "export_disk_bytes": int(total * DISK_BYTES_PER_TOKEN),
            "export_s": (load[0] + pf[0] + dec[0], load[1] + pf[1] + dec[1]),
            "train_tokens": stage_toks, "train_s": tr}


def fmt_dur(lo: float, hi: float) -> str:
    def f(s: float) -> str:
        return f"{s / 3600:.1f} h" if s >= 3600 else (
            f"{s / 60:.1f} min" if s >= 60 else f"{s:.0f} s")
    return f"{f(lo)} - {f(hi)}"


def export_log_path(args) -> Path:
    return Path(args.export_dir) / "corpus_export_log.jsonl"


def completed_doc_ids(args) -> set[str]:
    done = set()
    p = export_log_path(args)
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["doc_id"])
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def run_export(docs: list[dict], args) -> int:
    Path(args.export_dir).mkdir(parents=True, exist_ok=True)
    done = completed_doc_ids(args)
    log = open(export_log_path(args), "a", encoding="utf-8")
    for i, d in enumerate(docs):
        doc_id = d.get("doc_id", f"idx{i}")
        if doc_id in done:
            continue
        cmd = export_cmd(d["text"], args)
        print(f"[export {i + 1}/{len(docs)}] doc={doc_id} "
              f"chars={len(d['text'])}", flush=True)
        r = subprocess.run(cmd, stdout=subprocess.DEVNULL)
        if r.returncode != 0:
            log.close()
            print(f"[FAIL] uka export rc={r.returncode} for doc {doc_id}",
                  file=sys.stderr)
            return r.returncode or 1
        log.write(json.dumps({"doc_id": doc_id, "domain": d.get("domain")}) + "\n")
        log.flush()
        done.add(doc_id)
    log.close()
    return 0


def run_eval_summary(args) -> int:
    metrics = Path(args.save_dir) / "metrics.jsonl"
    if not metrics.exists():
        print(f"[FAIL] no metrics.jsonl in {args.save_dir}", file=sys.stderr)
        return 1
    rows = [json.loads(ln) for ln in metrics.read_text().splitlines() if ln.strip()]
    tail = rows[-min(10, len(rows)):]
    summary = {
        "stage": args.stage, "steps": rows[-1]["step"],
        "tokens": rows[-1]["tokens"], "final_loss": rows[-1]["loss"],
        "tail_mean_loss": round(sum(r["loss"] for r in tail) / len(tail), 6),
        "tail_top1": rows[-1]["top1"], "tail_top5": rows[-1]["top5"],
        "n_metrics_rows": len(rows),
    }
    out = Path(args.save_dir) / "eval_summary.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[eval] steps={summary['steps']} tokens={summary['tokens']} "
          f"final_loss={summary['final_loss']} tail_top1={summary['tail_top1']}")
    print(f"[eval] summary -> {out}")
    return 0


def dry_run(docs: list[dict], args) -> int:
    est = estimate(docs, args)
    print("=== DFly2 pipeline dry-run ===")
    print(f"corpus      : {args.corpus} ({est['docs']} docs, "
          f"{est['prompt_tokens']} prompt approx-tokens)")
    print(f"export dir  : {args.export_dir}")
    print(f"save dir    : {args.save_dir}")
    print(f"stage       : {args.stage} ({STAGE_TOKENS[args.stage]} tokens)")
    print(f"gpu-run     : {args.gpu_run or 'off'}   device: {args.device}")
    print()
    steps = args.steps.split(",")
    if "export" in steps:
        sample = export_cmd("<<doc text>>", args)
        print(f"[1] export (P1): {est['docs']} x uka invocation")
        print(f"    cmd: {shlex.join(sample)}")
        if est["docs"] > 1:
            print(f"    ... ({est['docs'] - 1} more documents)")
        print(f"    est tokens : {est['export_tokens']} "
              f"(+{args.gen_tokens} gen/doc)")
        print(f"    est disk   : {est['export_disk_bytes'] / 2**20:.1f} MiB "
              f"({DISK_BYTES_PER_TOKEN} B/token)")
        print(f"    est time   : {fmt_dur(*est['export_s'])} "
              f"(incl. {est['docs']}x model load)")
    if "verify" in steps:
        export_dir = Path(args.export_dir)
        vcmd = ([sys.executable, str(READER), "--verify", args.export_dir]
                if (export_dir / "dfly2_test_manifest.json").exists()
                else [sys.executable, str(READER), "--head", args.export_dir, "2"])
        print(f"[2] verify: {shlex.join(vcmd)}"
              + ("" if (export_dir / 'dfly2_test_manifest.json').exists()
                 else "  (no manifest: structural --head check)"))
    if "train" in steps:
        print(f"[3] train ({args.stage}): {shlex.join(train_cmd(args))}")
        print(f"    est tokens : {est['train_tokens']}")
        print(f"    est time   : {fmt_dur(*est['train_s'])}")
    if "eval" in steps:
        print(f"[4] eval: summarize {args.save_dir}/metrics.jsonl "
              f"-> eval_summary.json")
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus", required=True, help="corpus JSONL (train split)")
    p.add_argument("--export-dir", required=True, help="teacher_export dir")
    p.add_argument("--save-dir", required=True, help="checkpoints/metrics dir")
    p.add_argument("--stage", choices=["s0", "s1"], default="s0")
    p.add_argument("--steps", default="export,verify,train,eval",
                   help="comma subset of export,verify,train,eval")
    p.add_argument("--uka", default="uka", help="uka binary path")
    p.add_argument("--model", required=True, help="model dir for uka -m")
    p.add_argument("--gen-tokens", type=int, default=0,
                   help="decode tokens appended per doc (-n; 0 = prefill only)")
    p.add_argument("--max-seq", type=int, default=8192)
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--gpu-run", choices=["r9700", "igpu", "all"], default=None,
                   help="wrap GPU commands as `gpu-run TARGET -- ...`")
    p.add_argument("--limit", type=int, default=None,
                   help="export at most N corpus documents")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--uka-extra", default=None,
                   help="extra args appended to each uka invocation")
    p.add_argument("--train-extra", default=None,
                   help="extra args appended to dfly2_train.py")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    docs = load_corpus(Path(args.corpus))
    if args.limit is not None:
        docs = docs[:args.limit]
    if not docs:
        print("[FAIL] empty corpus", file=sys.stderr)
        return 1
    if args.dry_run:
        return dry_run(docs, args)

    steps = args.steps.split(",")
    if "export" in steps:
        rc = run_export(docs, args)
        if rc:
            return rc
    if "verify" in steps:
        r = subprocess.run(verify_cmd(args))
        if r.returncode != 0:
            return r.returncode
    if "train" in steps:
        r = subprocess.run(train_cmd(args))
        if r.returncode != 0:
            return r.returncode
    if "eval" in steps:
        return run_eval_summary(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
