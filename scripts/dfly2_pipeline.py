#!/usr/bin/env python3
"""DFly2 local-distillation end-to-end pipeline driver (P3 -> P1 -> P2/P4).

Orchestrates, over a corpus JSONL built by scripts/dfly2_corpus_prep.py:

  export   P1 teacher export. Two modes:
             serve   (default) ONE `uka --serve` process exports every doc in
                     one session via HTTP POSTs (scripts/dfly2_export_session.py)
                     -- one model load total, prompts travel in the request
                     body so gpu-run's per-arg size cap cannot reject large
                     docs. The server applies the real chat template, so
                     with --gen-tokens > 0 the exported records include the
                     target's own self-generated text.
             per-doc one `uka -p ...` invocation per document (legacy; uka
                     reloads the model every doc). Prompts are passed via
                     files in <export-dir>/prompts/ + `bash -c '$(cat f)'`
                     so even this path never puts doc text on the gpu-run
                     command line.
           Doc prompts are written as files under <export-dir>/prompts/ and
           referenced from <export-dir>/export_manifest.jsonl (workspace, not
           /tmp -- visible inside the gpu-run job container).
           corpus_export_log.jsonl tracks completed doc_ids plus each doc's
           prompt_tokens boundary (used by --anchor-region generated) so
           reruns resume. The teacher configuration used (EXL3, --kv-int8,
           sampling, gen_tokens) is pinned into meta.json["teacher"].
  verify   shard check: `dfly2_shard_reader.py --verify EXPORT_DIR` when a
           dfly2_test_manifest.json is present (test exports), otherwise a
           structural `--head` parse + shard/record count.
  train    P2/P4: `dfly2_train.py --export-dir EXPORT_DIR --save-dir SAVE_DIR
           --stage s0|s1 [--device DEV]`. With --gen-tokens > 0 the pipeline
           also passes --anchor-region generated (train only on the target's
           self-generated region); --eval-export-dir forwards as
           --val-export-dir so val_* metrics come from the corpus_prep eval
           split rather than in-train held-out docs. The same teacher
           settings are re-asserted at train time via --require-teacher-meta
           + --expect-teacher, so an export made with a different
           deployment config fails fast instead of training on wrong KV.
  eval     summarize SAVE_DIR/metrics.jsonl into SAVE_DIR/eval_summary.json.

`--dry-run` prints the full command plan, the estimated shard disk usage
(11.4 KiB per exported token, P3 estimate basis) and a rough time range,
without executing anything.

`--gpu-run {r9700,igpu,all}` wraps GPU-touching commands (uka export, training)
as `gpu-run TARGET -- <cmd>`; CPU steps (verify, eval) are never wrapped.
--gpu-timeout/--gpu-idle-max extend gpu-run limits for the long-lived serve
export (model load is silent for minutes, so idle-max defaults to 3600s).

Example (S0, dry-run only, no GPU):
    python3 scripts/dfly2_pipeline.py \
        --corpus corpus_out/corpus_train_s0.jsonl \
        --export-dir run/export --save-dir run/ckpt --stage s0 \
        --model /path/to/model --dry-run
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
READER = SCRIPTS / "dfly2_shard_reader.py"
TRAIN = SCRIPTS / "dfly2_train.py"
SESSION = SCRIPTS / "dfly2_export_session.py"

STAGE_TOKENS = {"s0": 10_000, "s1": 100_000}
# P3 disk-estimate basis: ~11.4 KiB of shard bytes per exported token.
DISK_BYTES_PER_TOKEN = int(11.4 * 1024)
CHAT_OVERHEAD_TOKENS = 8          # <|im_start|>user\n ... wrapper (approx)

# rough planning ranges (heuristics, not guarantees)
LOAD_S = (60.0, 240.0)            # uka model load (once in serve mode)
PREFILL_TOK_S = (2_000.0, 8_000.0)
DECODE_TOK_S = (50.0, 150.0)
TRAIN_TOK_S = (500.0, 3_000.0)

PROMPT_TOK_RE = re.compile(r"Prompt tokens:\s*(\d+)")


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


def gpu_wrap(cmd: list[str], args, extra: list[str] | None = None) -> list[str]:
    if not args.gpu_run:
        return cmd
    return ["gpu-run", args.gpu_run] + (extra or []) + ["--"] + cmd


def teacher_config(args, mode: str) -> dict:
    """Deployment-pinned teacher settings (student reads teacher KV, so the
    export must match deployment: EXL3 checkpoint, --kv-int8, same QSA +
    sampling config). Recorded into meta.json['teacher'] after export."""
    return {
        "export_mode": mode,
        "uka": args.uka, "model": args.model, "exl3": args.exl3,
        "kv_int8": bool(args.kv_int8), "max_seq": args.max_seq,
        "gen_tokens": args.gen_tokens,
        "sampling": {"temp": args.temp, "top_p": args.top_p,
                     "top_k": args.top_k,
                     "repeat_penalty": args.repeat_penalty,
                     "seed": args.seed},
        "uka_extra": args.uka_extra,
    }


def pin_teacher_meta(export_dir: Path, teacher: dict) -> None:
    mp = Path(export_dir) / "meta.json"
    if not mp.exists():
        return
    meta = json.loads(mp.read_text(encoding="utf-8"))
    meta["teacher"] = teacher
    mp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def teacher_flags(args) -> list[str]:
    cmd = []
    if args.exl3:
        cmd += ["--exl3", args.exl3]
    if args.kv_int8:
        cmd += ["--kv-int8"]
    if args.temp is not None:
        cmd += ["--temp", str(args.temp)]
    if args.top_p is not None:
        cmd += ["--top-p", str(args.top_p)]
    if args.top_k is not None:
        cmd += ["--top-k", str(args.top_k)]
    if args.repeat_penalty is not None:
        cmd += ["--repeat-penalty", str(args.repeat_penalty)]
    return cmd


# --------------------------------------------------------------------------- #
# prompt files + manifest (prompts live in the workspace, never argv or /tmp)
# --------------------------------------------------------------------------- #


def prompt_dir(export_dir: Path) -> Path:
    return Path(export_dir) / "prompts"


def write_prompts_and_manifest(docs: list[dict], export_dir: Path) -> Path:
    """Write one prompt file per doc under <export-dir>/prompts/ and a
    manifest JSONL {"doc_id","prompt_file","domain"} per line. Idempotent:
    existing files are left untouched (resume-safe)."""
    pdir = prompt_dir(export_dir)
    pdir.mkdir(parents=True, exist_ok=True)
    manifest = Path(export_dir) / "export_manifest.jsonl"
    entries = []
    for i, d in enumerate(docs):
        doc_id = d.get("doc_id", f"idx{i}")
        rel = f"prompts/doc_{i:06d}.txt"
        p = Path(export_dir) / rel
        if not p.exists():
            p.write_text(d["text"], encoding="utf-8")
        entries.append({"doc_id": doc_id, "prompt_file": rel,
                        "domain": d.get("domain")})
    manifest.write_text("".join(json.dumps(e) + "\n" for e in entries),
                        encoding="utf-8")
    return manifest


def export_log_path(export_dir: Path) -> Path:
    return Path(export_dir) / "corpus_export_log.jsonl"


def completed_doc_ids(export_dir: Path) -> set[str]:
    done = set()
    p = export_log_path(export_dir)
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["doc_id"])
            except (json.JSONDecodeError, KeyError):
                continue
    return done


# --------------------------------------------------------------------------- #
# export modes
# --------------------------------------------------------------------------- #


def serve_export_cmd(manifest: Path, export_dir: Path, args) -> list[str]:
    cmd = [sys.executable, str(SESSION),
           "--uka", args.uka, "--model", args.model,
           "--export-dir", str(export_dir), "--manifest", str(manifest),
           "--gen-tokens", str(args.gen_tokens),
           "--max-seq", str(args.max_seq),
           "--seed", str(args.seed)]
    if args.exl3:
        cmd += ["--exl3", args.exl3]
    if args.kv_int8:
        cmd += ["--kv-int8"]
    if args.temp is not None:
        cmd += ["--temp", str(args.temp)]
    if args.top_p is not None:
        cmd += ["--top-p", str(args.top_p)]
    if args.top_k is not None:
        cmd += ["--top-k", str(args.top_k)]
    if args.repeat_penalty is not None:
        cmd += ["--repeat-penalty", str(args.repeat_penalty)]
    if args.uka_extra:
        cmd += ["--uka-extra", args.uka_extra]
    extra = []
    if args.gpu_timeout:
        extra += ["--timeout", str(args.gpu_timeout)]
    if args.gpu_idle_max:
        extra += ["--idle-max", str(args.gpu_idle_max)]
    return gpu_wrap(cmd, args, extra)


def perdoc_cmd(prompt_file: Path, export_dir: Path, args) -> list[str]:
    """Single-shot uka for one doc. The prompt is read from a workspace file
    INSIDE the job (bash -c '$(cat f)') -- doc text never crosses the gpu-run
    argv boundary (each gpu-run arg is capped at ~4KB)."""
    script = ('exec "$UKA_BIN" -m "$UKA_MODEL" -p "$(cat "$1")" -n "$2" '
              '--max-seq "$3" --export-dfly2 "$4" $UKA_EXTRA')
    env_args = ["env", f"UKA_BIN={args.uka}", f"UKA_MODEL={args.model}",
                f"UKA_EXTRA={' '.join(teacher_flags(args))}"
                + (f" {args.uka_extra}" if args.uka_extra else "")]
    cmd = env_args + ["bash", "-c", script, "uka-export",
                      str(prompt_file), str(args.gen_tokens),
                      str(args.max_seq), str(export_dir)]
    return gpu_wrap(cmd, args)


def run_export(docs: list[dict], args, export_dir: Path) -> int:
    export_dir.mkdir(parents=True, exist_ok=True)
    manifest = write_prompts_and_manifest(docs, export_dir)
    if args.export_mode == "serve":
        cmd = serve_export_cmd(manifest, export_dir, args)
        print(f"[export] serve session: {len(docs)} docs, one uka process",
              flush=True)
        print(f"[export] cmd: {shlex.join(cmd)}", flush=True)
        r = subprocess.run(cmd)
        if r.returncode == 85:
            print("[preempted] export session stopped (stop-file/signal); "
                  "re-run to resume unfinished docs", file=sys.stderr)
            return 85
        if r.returncode != 0:
            return r.returncode
        pin_teacher_meta(export_dir, teacher_config(args, "serve"))
        return 0

    # per-doc fallback: still prompt-file based, one model load per doc
    done = completed_doc_ids(export_dir)
    entries = [json.loads(ln) for ln in manifest.read_text().splitlines()
               if ln.strip()]
    log = open(export_log_path(export_dir), "a", encoding="utf-8")
    for i, e in enumerate(entries):
        doc_id = e["doc_id"]
        if doc_id in done:
            continue
        cmd = perdoc_cmd(Path(export_dir) / e["prompt_file"], export_dir, args)
        print(f"[export {i + 1}/{len(entries)}] doc={doc_id}", flush=True)
        r = subprocess.run(cmd, stdout=subprocess.DEVNULL,
                           stderr=subprocess.PIPE, text=True)
        if r.returncode != 0:
            log.close()
            print(f"[FAIL] uka export rc={r.returncode} for doc {doc_id}",
                  file=sys.stderr)
            return r.returncode or 1
        m = PROMPT_TOK_RE.search(r.stderr or "")
        log.write(json.dumps({
            "doc_id": doc_id, "domain": e.get("domain"), "mode": "per-doc",
            "prompt_tokens": int(m.group(1)) if m else None,
            "gen_tokens_requested": args.gen_tokens}) + "\n")
        log.flush()
        done.add(doc_id)
    log.close()
    pin_teacher_meta(export_dir, teacher_config(args, "per-doc"))
    return 0


def verify_cmd(args, export_dir: Path | None = None) -> list[str]:
    ed = Path(export_dir or args.export_dir)
    if (ed / "dfly2_test_manifest.json").exists():
        return [sys.executable, str(READER), "--verify", str(ed)]
    return [sys.executable, str(READER), "--head", str(ed), "2"]


def train_cmd(args) -> list[str]:
    cmd = [sys.executable, str(TRAIN),
           "--export-dir", args.export_dir, "--save-dir", args.save_dir,
           "--stage", args.stage, "--device", args.device,
           "--seed", str(args.seed)]
    if args.gen_tokens > 0:
        # exports contain prompt + self-generated region; supervise only the
        # generated anchors so the student learns target outputs, not
        # human-text continuation
        cmd += ["--anchor-region", "generated"]
    if args.eval_export_dir:
        cmd += ["--val-export-dir", args.eval_export_dir]
    # assert the export was pinned with THIS deployment config (student
    # reads teacher KV; an export made with different exl3/kv-int8 would
    # teach the wrong distribution)
    cmd += ["--require-teacher-meta",
            "--expect-teacher",
            f"kv_int8={'true' if args.kv_int8 else 'false'}",
            "--expect-teacher", f"gen_tokens={args.gen_tokens}"]
    if args.exl3:
        cmd += ["--expect-teacher", f"exl3={args.exl3}"]
    if args.train_extra:
        cmd += shlex.split(args.train_extra)
    return gpu_wrap(cmd, args)


def estimate(docs: list[dict], args) -> dict:
    prompt_toks = sum(int(d.get("approx_tokens") or len(d["text"]) // 4)
                      + CHAT_OVERHEAD_TOKENS for d in docs)
    gen_toks = args.gen_tokens * len(docs)
    total = prompt_toks + gen_toks
    n_loads = 1 if args.export_mode == "serve" else len(docs)
    load = (LOAD_S[0] * n_loads, LOAD_S[1] * n_loads)
    pf = (prompt_toks / PREFILL_TOK_S[1], prompt_toks / PREFILL_TOK_S[0])
    dec = (gen_toks / DECODE_TOK_S[1], gen_toks / DECODE_TOK_S[0])
    stage_toks = STAGE_TOKENS[args.stage]
    tr = (stage_toks / TRAIN_TOK_S[1], stage_toks / TRAIN_TOK_S[0])
    return {"docs": len(docs), "prompt_tokens": prompt_toks,
            "gen_tokens": gen_toks, "export_tokens": total,
            "export_disk_bytes": int(total * DISK_BYTES_PER_TOKEN),
            "export_s": (load[0] + pf[0] + dec[0], load[1] + pf[1] + dec[1]),
            "n_loads": n_loads,
            "train_tokens": stage_toks, "train_s": tr}


def fmt_dur(lo: float, hi: float) -> str:
    def f(s: float) -> str:
        return f"{s / 3600:.1f} h" if s >= 3600 else (
            f"{s / 60:.1f} min" if s >= 60 else f"{s:.0f} s")
    return f"{f(lo)} - {f(hi)}"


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
    print(f"export dir  : {args.export_dir}   mode: {args.export_mode}")
    print(f"save dir    : {args.save_dir}")
    print(f"stage       : {args.stage} ({STAGE_TOKENS[args.stage]} tokens)")
    print(f"gpu-run     : {args.gpu_run or 'off'}   device: {args.device}")
    if args.eval_corpus:
        print(f"eval corpus : {args.eval_corpus} -> {args.eval_export_dir}")
    print()
    steps = args.steps.split(",")
    if "export" in steps:
        export_dir = Path(args.export_dir)
        print(f"[1] export (P1): {est['docs']} docs, mode={args.export_mode}")
        if args.export_mode == "serve":
            manifest = export_dir / "export_manifest.jsonl"
            cmd = serve_export_cmd(manifest, export_dir, args)
            print(f"    ONE uka --serve process for all docs "
                  f"({est['n_loads']} model load total)")
            print(f"    manifest : {manifest} "
                  f"(prompts -> {export_dir}/prompts/)")
            print(f"    cmd: {shlex.join(cmd)}")
        else:
            p = export_dir / "prompts" / "doc_000000.txt"
            cmd = perdoc_cmd(p, export_dir, args)
            print(f"    {est['docs']} x uka invocation "
                  f"(prompt via file {p} + cat, not argv)")
            print(f"    cmd: {shlex.join(cmd)}")
        print(f"    est tokens : {est['export_tokens']} "
              f"(+{args.gen_tokens} gen/doc)")
        print(f"    est disk   : {est['export_disk_bytes'] / 2**20:.1f} MiB "
              f"({DISK_BYTES_PER_TOKEN} B/token)")
        print(f"    est time   : {fmt_dur(*est['export_s'])} "
              f"(incl. {est['n_loads']}x model load)")
        print(f"    teacher    : exl3={args.exl3} kv_int8={args.kv_int8} "
              f"-> pinned into meta.json")
    if "verify" in steps:
        vcmd = verify_cmd(args)
        ed = Path(args.export_dir)
        print(f"[2] verify: {shlex.join(vcmd)}"
              + ("" if (ed / 'dfly2_test_manifest.json').exists()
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
    p.add_argument("--export-mode", choices=["serve", "per-doc"],
                   default="serve",
                   help="serve: one uka --serve process exports all docs "
                        "(one model load, prompts via HTTP body); "
                        "per-doc: legacy one-shot uka per doc")
    p.add_argument("--uka", default="uka", help="uka binary path")
    p.add_argument("--model", required=True, help="model dir for uka -m")
    p.add_argument("--exl3", default=None,
                   help="EXL3 checkpoint dir (must match deployment)")
    p.add_argument("--kv-int8", action="store_true",
                   help="teacher export with int8 KV (must match deployment)")
    p.add_argument("--gen-tokens", type=int, default=256,
                   help="target self-generation per doc; >0 produces "
                        "generated-region anchors (0 = prefill only)")
    p.add_argument("--max-seq", type=int, default=8192)
    p.add_argument("--temp", type=float, default=None,
                   help="teacher sampling temperature (deployment parity)")
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--repeat-penalty", type=float, default=None)
    p.add_argument("--eval-corpus", default=None,
                   help="corpus_eval_*.jsonl from corpus_prep; exported to "
                        "--eval-export-dir for held-out validation")
    p.add_argument("--eval-export-dir", default=None,
                   help="separate teacher export dir for validation "
                        "(forwarded to dfly2_train --val-export-dir)")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--gpu-run", choices=["r9700", "igpu", "all"], default=None,
                   help="wrap GPU commands as `gpu-run TARGET -- ...`")
    p.add_argument("--gpu-timeout", type=int, default=14400,
                   help="gpu-run --timeout seconds for the serve export "
                        "(0 = gpu-run default)")
    p.add_argument("--gpu-idle-max", type=int, default=3600,
                   help="gpu-run --idle-max seconds; model load is silent, "
                        "so keep this generous (0 = gpu-run default)")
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
    if args.eval_corpus and not args.eval_export_dir:
        print("[FAIL] --eval-corpus requires --eval-export-dir",
              file=sys.stderr)
        return 1
    if args.dry_run:
        return dry_run(docs, args)

    steps = args.steps.split(",")
    if "export" in steps:
        rc = run_export(docs, args, Path(args.export_dir))
        if rc:
            return rc
        if args.eval_corpus:
            eval_docs = load_corpus(Path(args.eval_corpus))
            if eval_docs:
                rc = run_export(eval_docs, args, Path(args.eval_export_dir))
                if rc:
                    return rc
    if "verify" in steps:
        r = subprocess.run(verify_cmd(args))
        if r.returncode != 0:
            return r.returncode
        if args.eval_export_dir and Path(args.eval_export_dir).exists():
            r = subprocess.run(verify_cmd(args, Path(args.eval_export_dir)))
            if r.returncode != 0:
                return r.returncode
    if "train" in steps:
        r = subprocess.run(train_cmd(args))
        if r.returncode == 85:
            print("[preempted] dfly2_train exited 85 (SIGUSR1/stop-file); "
                  "re-run with the same --save-dir to resume from the "
                  "newest valid generation", file=sys.stderr)
            return 85
        if r.returncode != 0:
            return r.returncode
    if "eval" in steps:
        return run_eval_summary(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
