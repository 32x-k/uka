#!/usr/bin/env python3
"""DFly2 multi-doc teacher export over a single `uka --serve` process.

One uka process loads the model once and exports teacher records for every
document in a manifest, instead of paying a full model reload per document
(the `--export-mode per-doc` pipeline path).  Prompts are read from files in
the workspace -- never from argv -- so gpu-run's per-arg size cap does not
apply (the prompt travels in the HTTP request body, not on a command line).

How it works:
  * spawns  uka -m MODEL --serve HOST:PORT --export-dfly2 EXPORT_DIR ...
    (export is enabled before the HTTP server starts, so every request's
    prefill + decode records are appended to the export shards), or
    attaches to an already-running server with --attach
  * waits for GET /health, then for each manifest entry POSTs
    /v1/chat/completions {"messages":[{"role":"user","content":prompt}],
    "max_tokens": GEN} -- the server applies the real Qwen chat template
    (<|im_start|>user\n... <|im_start|>assistant\n), so generated tokens are
    the target's own self-generated text, exactly as at inference
  * appends one line per completed doc to
    <export-dir>/corpus_export_log.jsonl including usage.prompt_tokens --
    dfly2_train.py --anchor-region generated uses that boundary to keep only
    anchors inside the model-generated region
  * already-logged doc_ids are skipped, so a killed session resumes
  * pins the exact teacher configuration used into meta.json["teacher"]

The manifest (<export-dir>/export_manifest.jsonl) is written by
dfly2_pipeline.py; each line is {"doc_id", "prompt_file", "domain"} with
prompt_file relative to the export dir (files live in the workspace, not
/tmp, so they are visible inside the gpu-run job container).

Example:
    python3 scripts/dfly2_export_session.py \
        --uka ./build/uka --model /path/to/model --exl3 /path/to/ckpt \
        --kv-int8 --export-dir run/export --gen-tokens 256
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PREEMPT_EXIT = 85            # same "preempted, resume me" code as dfly2_train
LOG_NAME = "corpus_export_log.jsonl"
MANIFEST_NAME = "export_manifest.jsonl"
_STOP = False


def _sigterm(_signum, _frame):
    global _STOP
    _STOP = True


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def http_json(url: str, payload: dict | None = None,
              timeout: float = 30.0) -> dict:
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def load_manifest(path: Path) -> list[dict]:
    entries = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            entries.append(json.loads(ln))
    return entries


def done_doc_ids(log_path: Path) -> set[str]:
    done = set()
    if log_path.exists():
        for ln in log_path.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(ln)["doc_id"])
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def count_export_records(export_dir: Path) -> int:
    """Total records committed to the export shards, read from the .idx
    headers only (n_records u64 at byte offset 24) -- cheap between docs.
    NOTE: the writer only flushes .idx on shard rotate/close, so this is 0
    while a one-shard session is still running."""
    total = 0
    for idx in sorted(export_dir.glob("shard_*.idx")):
        with open(idx, "rb") as f:
            hdr = f.read(40)
        if len(hdr) >= 32 and hdr[:8] == b"DFLY2IDX":
            total += int.from_bytes(hdr[24:32], "little")
    return total


def doc_record_count(usage: dict, finish: str | None) -> int:
    """Records a completed doc appends: prompt+completion tokens, minus the
    final generated token's record when generation hit the token cap
    (finish_reason 'length'): that last token's export happens on the next
    decode iteration which never runs.  Verified exact on all docs of the
    first real export (24 length-docs -1, 8 stop-docs exact)."""
    n = int(usage.get("prompt_tokens") or 0) + int(
        usage.get("completion_tokens") or 0)
    if finish == "length":
        n -= 1
    return n


def cumulative_record_start(log_path: Path) -> int:
    """Cumulative record offset from the existing log's record ranges."""
    cum = 0
    if log_path.exists():
        for ln in log_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                e = json.loads(ln)
                cum = max(cum, int(e.get("record_end") or 0))
            except (json.JSONDecodeError, ValueError):
                continue
    return cum


def uka_argv(args, port: int) -> list[str]:
    cmd = [args.uka, "-m", args.model,
           "--serve", f"127.0.0.1:{port}",
           "--export-dfly2", args.export_dir,
           "--max-seq", str(args.max_seq),
           "-n", str(args.gen_tokens)]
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
        cmd += shlex.split(args.uka_extra)
    return cmd


def teacher_meta(args) -> dict:
    """Deployment-pinned teacher configuration recorded into meta.json:
    the student reads teacher KV/logits, so export must match deployment
    (EXL3 checkpoint, --kv-int8 cache, identical QSA/sampling settings)."""
    return {
        "export_mode": "serve" if not args.attach else "attach",
        "uka": args.uka,
        "model": args.model,
        "exl3": args.exl3,
        "kv_int8": bool(args.kv_int8),
        "max_seq": args.max_seq,
        "gen_tokens": args.gen_tokens,
        "sampling": {"temp": args.temp, "top_p": args.top_p,
                     "top_k": args.top_k,
                     "repeat_penalty": args.repeat_penalty,
                     "seed": args.seed},
        "uka_extra": args.uka_extra,
    }


def pin_teacher_meta(export_dir: str | Path, teacher: dict) -> None:
    """Merge the teacher config into meta.json (pure JSON merge; uka writes
    the file at writer-open, this adds the "teacher" key afterwards)."""
    mp = Path(export_dir) / "meta.json"
    meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
    meta["teacher"] = teacher
    mp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def wait_health(base: str, proc: subprocess.Popen | None,
                timeout_s: float) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(
                f"uka exited rc={proc.returncode} while loading")
        try:
            http_json(base + "/health", timeout=5.0)
            return
        except Exception:
            time.sleep(2.0)
    raise RuntimeError(f"uka --serve did not become healthy in {timeout_s}s")


def run_session(args) -> int:
    export_dir = Path(args.export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(Path(args.manifest or export_dir / MANIFEST_NAME))
    if not manifest:
        print("[FAIL] empty export manifest", file=sys.stderr)
        return 1
    log_path = Path(args.log or export_dir / LOG_NAME)
    done = done_doc_ids(log_path)
    todo = [e for e in manifest if e.get("doc_id") not in done]
    print(f"[export-session] {len(manifest)} docs in manifest, "
          f"{len(done)} done, {len(todo)} to go", flush=True)
    if not todo:
        pin_teacher_meta(export_dir, teacher_meta(args))
        return 0

    port = args.port or free_port()
    base = f"http://127.0.0.1:{port}"
    proc = None
    if not args.attach:
        # UKA_CKPT_AUTOSAVE would let a RAM checkpoint restore skip prefill
        # records; the env is scrubbed so every doc exports its full range.
        env = dict(os.environ)
        env.pop("UKA_CKPT_AUTOSAVE", None)
        cmd = uka_argv(args, port)
        print(f"[export-session] spawn: {shlex.join(cmd)}", flush=True)
        proc = subprocess.Popen(cmd, env=env)
    try:
        wait_health(base, proc, args.load_timeout)
        cum = cumulative_record_start(log_path)
        log = open(log_path, "a", encoding="utf-8")
        try:
            for i, e in enumerate(todo):
                if _STOP or (args.stop_file
                             and Path(args.stop_file).exists()):
                    print("[export-session] preempted; resume re-runs "
                          "unfinished docs", flush=True)
                    return PREEMPT_EXIT
                doc_id = e.get("doc_id", f"idx{i}")
                pfile = export_dir / e["prompt_file"]
                text = pfile.read_text(encoding="utf-8")
                payload = {
                    "messages": [{"role": "user", "content": text}],
                    "max_tokens": args.gen_tokens,
                    "stream": False,
                }
                for key, val in (("temperature", args.temp),
                                 ("top_p", args.top_p),
                                 ("top_k", args.top_k),
                                 ("repeat_penalty", args.repeat_penalty)):
                    if val is not None:
                        payload[key] = val
                if args.seed is not None:
                    payload["seed"] = args.seed + i
                r = http_json(base + "/v1/chat/completions", payload,
                              timeout=args.req_timeout)
                usage = r.get("usage") or {}
                choice = (r.get("choices") or [{}])[0]
                # shard record range this doc appended; dfly2_train maps
                # docs to prompt boundaries by record_start.  Derived from
                # the token counts (idx headers only flush at writer close).
                n_rec = doc_record_count(usage, choice.get("finish_reason"))
                log.write(json.dumps({
                    "doc_id": doc_id, "domain": e.get("domain"),
                    "mode": "serve",
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "finish_reason": choice.get("finish_reason"),
                    "record_start": cum,
                    "record_end": cum + n_rec,
                }) + "\n")
                log.flush()
                cum += n_rec
                done.add(doc_id)
                print(f"[export-session {i + 1}/{len(todo)}] doc={doc_id} "
                      f"prompt_tok={usage.get('prompt_tokens')} "
                      f"gen_tok={usage.get('completion_tokens')}", flush=True)
        finally:
            log.close()
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    # reconcile: with uka gone the idx headers are flushed; a mismatch means
    # a torn partial doc is inside the shard and cumulative ranges may be
    # shifted for docs after it.
    total = count_export_records(export_dir)
    if total and total != cum:
        print(f"[export-session] WARNING: shard holds {total} records but "
              f"the log accounts for {cum} -- a torn doc left stray records; "
              "record_start/end may be shifted after it", file=sys.stderr,
              flush=True)
    pin_teacher_meta(export_dir, teacher_meta(args))
    print(f"[export-session] done: {len(done)}/{len(manifest)} docs; "
          f"teacher config pinned into meta.json", flush=True)
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--uka", default="uka", help="uka binary path")
    p.add_argument("--model", required=True, help="model dir for uka -m")
    p.add_argument("--exl3", default=None, help="EXL3 checkpoint dir")
    p.add_argument("--kv-int8", action="store_true",
                   help="export with int8 KV cache (must match deployment)")
    p.add_argument("--export-dir", required=True)
    p.add_argument("--manifest", default=None,
                   help="default: <export-dir>/export_manifest.jsonl")
    p.add_argument("--log", default=None,
                   help="default: <export-dir>/corpus_export_log.jsonl")
    p.add_argument("--attach", action="store_true",
                   help="connect to an already-running uka --serve instead "
                        "of spawning one (requires --port)")
    p.add_argument("--port", type=int, default=None,
                   help="server port (default: auto-pick a free port)")
    p.add_argument("--gen-tokens", type=int, default=256,
                   help="max_tokens per request (0 = prefill-only export)")
    p.add_argument("--max-seq", type=int, default=8192)
    p.add_argument("--temp", type=float, default=None)
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--repeat-penalty", type=float, default=None)
    p.add_argument("--seed", type=int, default=0,
                   help="base sampling seed; doc i uses seed+i")
    p.add_argument("--load-timeout", type=float, default=900.0,
                   help="max seconds to wait for /health (model load)")
    p.add_argument("--req-timeout", type=float, default=3600.0,
                   help="max seconds per completion request")
    p.add_argument("--stop-file", default=None,
                   help="exit 85 between docs if this path exists")
    p.add_argument("--uka-extra", default=None,
                   help="extra args appended to the spawned uka command")
    return p.parse_args(argv)


def main(argv=None) -> int:
    signal.signal(signal.SIGTERM, _sigterm)
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, _sigterm)
    args = parse_args(argv)
    if args.attach and args.port is None:
        print("[FAIL] --attach requires --port", file=sys.stderr)
        return 1
    return run_session(args)


if __name__ == "__main__":
    sys.exit(main())
