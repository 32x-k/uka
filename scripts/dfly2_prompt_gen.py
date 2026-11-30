#!/usr/bin/env python3
"""DFly2 prompt generation: let the target (uka) write the prompts it will
later answer during teacher export.

Why prompts and not documents: the drafter must predict the TARGET's own
outputs, so teacher export prompts the target and trains on its
continuation (dfly2_pipeline.py --gen-tokens, --anchor-region generated).
What matters here is that the prompts look like real usage.  Default mix
(--mix): 60% coding-agent requests, 40% Japanese conversation/research.

Domains:
  code_agent  an excerpt of a tracked source file from --repo (your own
              repositories) + a concrete developer request about it, written
              by the target (task types rotate: bug fix, feature, refactor,
              tests, explanation, review, performance, docs).  The corpus
              prompt is "<file excerpt>\\n\\n<request>".  Request language
              mixes Japanese/English (--code-ja-ratio).
  ja_chat     a Japanese message a user would send to an assistant, by
              category x style; optional --ja-examples file (one example
              per line) is shown as tone reference.

No other AI's output is used anywhere: prompts are written by the target
itself from your repositories / category lists.

Pipeline:
  generate  spawn `uka --serve` (NO --export-dfly2) or --attach, request
            batches of prompts as a JSON array, append every raw result to
            <out>/prompts_raw.jsonl (resumable: reruns continue to the
            targets).  Thinking (<think>...</think>) is stripped; a
            " /no_think" hint is appended by default (--no-think-hint "").
  build     filter (length, leftover template tokens, answer-like output),
            exact + near-duplicate removal (character 4-gram MinHash, works
            for Japanese), per-domain train/eval split, then writes
            corpus_train.jsonl / corpus_eval.jsonl (dfly2_pipeline.py
            --corpus / --eval-corpus format), stats.json and preview.md
            (samples for a human to read before exporting).

Run it on the GPU through gpu-run (it spawns uka inside the job):
    gpu-run all --detach -- python3 scripts/dfly2_prompt_gen.py \\
        --uka ./build/uka --model /path/GGUF --exl3 /path/EXL3 --kv-int8 \\
        --repo ~/projects/uka --repo ~/agent-sandbox \\
        --out run/prompts --total 200
    python3 scripts/dfly2_prompt_gen.py --out run/prompts --build-only

Source files are taken from `git ls-files` only (never ignored/untracked
files) and paths that look like secrets/keys/env files are skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dfly2_corpus_prep import (CODE_EXTS, MH_BANDS, MH_PERMS,  # noqa: E402
                               approx_tokens, minhash_sig, subseed)
from dfly2_export_session import free_port, http_json, wait_health  # noqa: E402

PREEMPT_EXIT = 85
RAW_NAME = "prompts_raw.jsonl"
DEFAULT_MIX = {"code_agent": 0.6, "ja_chat": 0.4}

CODE_TASKS = [
    ("bugfix", "バグの修正（症状や再現条件を具体的に書く）"),
    ("feature", "小さな機能の追加"),
    ("refactor", "リファクタリング（読みやすさ・重複の削減など）"),
    ("tests", "テストの追加"),
    ("explain", "このコードの動きの説明"),
    ("review", "このコードのレビュー（問題点の指摘）"),
    ("perf", "性能の改善（速くする・メモリーを減らす）"),
    ("docs", "コメントやドキュメントの追加・修正"),
    ("debug", "エラーの原因調査（エラーメッセージやログを添えて）"),
    ("api", "関数やインターフェースの変更と、その呼び出し元の修正"),
]
JA_CATEGORIES = [
    "プログラミングの概念", "ソフトウェア開発の進め方", "Linux やコマンドライン",
    "GPU・機械学習", "自然科学", "歴史", "地理・旅行", "日常生活の困りごと",
    "健康・運動", "料理", "日本語・言葉の意味", "経済・お金", "法律や制度の基本",
    "ニュースや社会の仕組み", "趣味（ゲーム・音楽・読書）", "仕事の相談",
    "調べものの依頼", "文章を書く手伝い", "比較して選ぶ相談", "手順を知りたい",
]
JA_STYLES = [
    "短い一言の質問", "背景を説明したうえでの詳しい質問", "2 つ以上のものの比較を頼む",
    "手順を教えてほしいという依頼", "意見やおすすめを求める", "誤解していそうな前提を含む質問",
    "箇条書きでまとめてほしいという依頼", "くだけた話し言葉の質問",
]
SECRET_RE = re.compile(
    r"(^|/)(\.env[^/]*|[^/]*secret[^/]*|[^/]*credential[^/]*|[^/]*passw[^/]*|"
    r"[^/]*api[_-]?key[^/]*|[^/]*\.pem|[^/]*\.key|id_rsa[^/]*|"
    r"[^/]*tokens?\.(json|txt|ya?ml|toml))$", re.I)
SKIP_DIR_RE = re.compile(r"(^|/)(build|dist|node_modules|third_party|vendor|"
                         r"\.git|__pycache__|models)(/|$)")
TEMPLATE_RE = re.compile(r"<\|im_(start|end)\|>|<\|endoftext\|>")
_STOP = False


def _sigterm(_s, _f):
    global _STOP
    _STOP = True


# --------------------------------------------------------------------------- #
# Source files
# --------------------------------------------------------------------------- #


def tracked_code_files(repo: Path, max_bytes: int) -> list[Path]:
    p = subprocess.run(["git", "-C", str(repo), "ls-files", "-z"],
                       capture_output=True)
    if p.returncode != 0:
        raise SystemExit(f"{repo}: not a git repository (git ls-files failed)")
    out = []
    for rel in p.stdout.decode("utf-8", "replace").split("\0"):
        if not rel or SECRET_RE.search(rel) or SKIP_DIR_RE.search(rel):
            continue
        if Path(rel).suffix.lower() not in CODE_EXTS:
            continue
        f = repo / rel
        try:
            if not f.is_file() or f.is_symlink() or f.stat().st_size > max_bytes:
                continue
        except OSError:
            continue
        out.append(f)
    return out


def excerpt(path: Path, max_chars: int, rng: random.Random
            ) -> tuple[str, int, int] | None:
    try:
        text = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return None
    lines = text.splitlines()
    if len(lines) < 5:
        return None
    total, start = 0, 0
    if len(text) > max_chars:
        start = rng.randrange(0, max(1, len(lines) - 5))
    end = start
    while end < len(lines) and total + len(lines[end]) + 1 <= max_chars:
        total += len(lines[end]) + 1
        end += 1
    if end - start < 5:
        return None
    return "\n".join(lines[start:end]), start + 1, end


LANG_OF_EXT = {".py": "python", ".c": "c", ".cc": "cpp", ".cpp": "cpp",
               ".cxx": "cpp", ".h": "cpp", ".hh": "cpp", ".hpp": "cpp",
               ".hip": "cpp", ".cu": "cpp", ".rs": "rust", ".go": "go",
               ".ts": "typescript", ".tsx": "tsx", ".js": "javascript",
               ".sh": "bash", ".java": "java"}


# --------------------------------------------------------------------------- #
# Meta prompts (what we ask the target to write)
# --------------------------------------------------------------------------- #


def code_meta(repo_name: str, rel: str, code: str, lang: str,
              tasks: list[str], english: bool) -> str:
    kinds = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(tasks))
    lang_line = ("Write each request in English." if english
                 else "依頼文は日本語で書いてください。")
    return (
        f"以下は、リポジトリ {repo_name} のファイル `{rel}` の一部です。\n\n"
        f"```{lang}\n{code}\n```\n\n"
        "このコードについて、開発者がコーディングエージェント（コードを読み書きする AI）"
        f"に送りそうな、具体的で現実的な依頼を {len(tasks)} 個書いてください。"
        f"依頼の種類はそれぞれ次のとおりです。\n{kinds}\n\n"
        f"{lang_line}答えや説明、前置きは書かず、依頼文だけを JSON の文字列の配列"
        '（例: ["依頼1", "依頼2"]）として出力してください。')


def ja_meta(category: str, styles: list[str], examples: list[str]) -> str:
    kinds = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(styles))
    ref = ""
    if examples:
        ref = "参考（このような雰囲気のメッセージ）:\n" + "\n".join(
            f"- {e}" for e in examples) + "\n\n"
    return (
        "ユーザーが AI アシスタントに日本語で送りそうなメッセージを "
        f"{len(styles)} 個書いてください。分野: {category}。"
        f"それぞれの形式は次のとおりです。\n{kinds}\n\n{ref}"
        "具体的な内容にしてください。答えや前置きは書かず、メッセージの本文だけを"
        ' JSON の文字列の配列（例: ["メッセージ1", "メッセージ2"]）として出力してください。')


# --------------------------------------------------------------------------- #
# Parsing / filtering
# --------------------------------------------------------------------------- #


def strip_thinking(text: str) -> tuple[str | None, bool]:
    """(visible text, had_thinking). None when thinking never closed."""
    had = "<think>" in text
    if "</think>" in text:
        return text.rsplit("</think>", 1)[1], True
    if had:
        return None, True
    return text, False


def parse_array(text: str) -> list[str] | None:
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    i, j = s.find("["), s.rfind("]")
    if i >= 0 and j > i:
        try:
            arr = json.loads(s[i:j + 1])
            if isinstance(arr, list) and all(isinstance(x, str) for x in arr):
                return arr
        except json.JSONDecodeError:
            pass
    # fallback: numbered / bulleted lines
    items = [re.sub(r"^\s*(?:\d+[.)．、]|[-*・])\s*", "", ln).strip()
             for ln in s.splitlines()]
    items = [x for x in items if x]
    return items or None


LABEL_RE = re.compile(r"^(依頼|質問|メッセージ|Request|Message)\s*\d*\s*[:：]\s*", re.I)


def clean_item(s: str) -> str:
    s = s.strip().strip('"「」“”').strip()
    return LABEL_RE.sub("", s).strip()


def reject_reason(s: str, domain: str) -> str | None:
    if TEMPLATE_RE.search(s) or "<think>" in s or "</think>" in s:
        return "template_tokens"
    n = len(s)
    if n < (12 if domain == "ja_chat" else 15):
        return "too_short"
    if n > 900:
        return "too_long"
    if s.count("\n") > 8 or "```" in s:
        return "answer_like"
    return None


def char_shingles(text: str, n: int = 4) -> set[int]:
    t = re.sub(r"\s+", " ", text.lower()).strip()
    if len(t) < n:
        t = t.ljust(n)
    return {int.from_bytes(hashlib.md5(t[i:i + n].encode()).digest()[:8], "little")
            for i in range(len(t) - n + 1)}


def near_dedup(items: list[dict], threshold: float) -> tuple[list[dict], int]:
    """MinHash-LSH over character 4-grams; exact Jaccard confirms."""
    rows = MH_PERMS // MH_BANDS
    buckets: dict[tuple, list[int]] = {}
    kept: list[dict] = []
    shingles: list[set[int]] = []
    removed = 0
    for it in items:
        sh = char_shingles(it["request"])
        sig = minhash_sig(sh)
        cands = set()
        keys = [(b, tuple(sig[b * rows:(b + 1) * rows])) for b in range(MH_BANDS)]
        for k in keys:
            cands.update(buckets.get(k, ()))
        if any(len(sh & shingles[c]) / max(1, len(sh | shingles[c])) >= threshold
               for c in cands):
            removed += 1
            continue
        idx = len(kept)
        kept.append(it)
        shingles.append(sh)
        for k in keys:
            buckets.setdefault(k, []).append(idx)
    return kept, removed


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #


def load_raw(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            continue
    return out


def accepted_counts(raw: list[dict]) -> dict[str, int]:
    c: dict[str, int] = {}
    for r in raw:
        if r.get("reject") is None:
            c[r["domain"]] = c.get(r["domain"], 0) + 1
    return c


def targets(args) -> dict[str, int]:
    mix = dict(DEFAULT_MIX)
    if args.mix:
        mix = {}
        for part in args.mix.split(","):
            k, _, v = part.partition("=")
            mix[k.strip()] = float(v)
    unknown = set(mix) - set(DEFAULT_MIX)
    if unknown:
        raise SystemExit(f"--mix: unknown domain(s) {sorted(unknown)}")
    s = sum(mix.values())
    return {d: int(round(args.total * w / s)) for d, w in mix.items() if w > 0}


def uka_cmd(args, port: int) -> list[str]:
    cmd = [args.uka, "-m", args.model, "--serve", f"127.0.0.1:{port}",
           "--max-seq", str(args.max_seq)]
    if args.exl3:
        cmd += ["--exl3", args.exl3]
    if args.kv_int8:
        cmd += ["--kv-int8"]
    if args.uka_extra:
        import shlex
        cmd += shlex.split(args.uka_extra)
    return cmd


def generate(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    raw_path = out / RAW_NAME
    raw = load_raw(raw_path)
    want = targets(args)
    have = accepted_counts(raw)
    todo = {d: max(0, n - have.get(d, 0)) for d, n in want.items()}
    print(f"[prompt-gen] targets {want}, have {have}, to go {todo}", flush=True)
    if not any(todo.values()):
        return 0

    files: list[tuple[str, Path, Path]] = []
    if todo.get("code_agent"):
        if not args.repo:
            raise SystemExit("code_agent prompts need at least one --repo")
        for r in args.repo:
            repo = Path(r).expanduser().resolve()
            fs = tracked_code_files(repo, args.max_file_bytes)
            print(f"[prompt-gen] {repo.name}: {len(fs)} source files", flush=True)
            files += [(repo.name, repo, f) for f in fs]
        if not files:
            raise SystemExit("no usable source files in --repo")
    examples: list[str] = []
    if args.ja_examples:
        examples = [l.strip() for l in Path(args.ja_examples).read_text(
            encoding="utf-8").splitlines() if l.strip()]

    port = args.port or free_port()
    base = f"http://127.0.0.1:{port}"
    proc = None
    if not args.attach:
        cmd = uka_cmd(args, port)
        print("[prompt-gen] spawn: " + " ".join(cmd), flush=True)
        proc = subprocess.Popen(cmd)
    req_no = len({r.get("req") for r in raw})
    try:
        wait_health(base, proc, args.load_timeout)
        with open(raw_path, "a", encoding="utf-8") as log:
            while any(v > 0 for v in todo.values()):
                if _STOP or (args.stop_file and Path(args.stop_file).exists()):
                    print("[prompt-gen] preempted; rerun to continue", flush=True)
                    return PREEMPT_EXIT
                dom = max(todo, key=lambda d: todo[d] / max(1, want[d]))
                rng = random.Random(subseed(args.seed, "req", req_no))
                meta_info: dict = {}
                if dom == "code_agent":
                    ex = None
                    for _ in range(20):
                        name, repo, f = rng.choice(files)
                        ex = excerpt(f, args.max_file_chars, rng)
                        if ex:
                            break
                    if not ex:
                        raise SystemExit("could not read any source excerpt")
                    code, l0, l1 = ex
                    rel = f.relative_to(repo).as_posix()
                    lang = LANG_OF_EXT.get(f.suffix.lower(), "")
                    tasks = rng.sample(CODE_TASKS, k=min(args.per_request, len(CODE_TASKS)))
                    english = rng.random() >= args.code_ja_ratio
                    meta = code_meta(name, rel, code, lang, [t[1] for t in tasks], english)
                    meta_info = {"repo": name, "path": rel, "lines": [l0, l1],
                                 "lang": lang, "tasks": [t[0] for t in tasks],
                                 "english": english}
                    header = (f"Repository {name}, file `{rel}` (lines {l0}-{l1}):"
                              if english else
                              f"リポジトリ {name} のファイル `{rel}`（{l0}〜{l1} 行目）:")
                    context = f"{header}\n```{lang}\n{code}\n```\n\n"
                else:
                    cat = rng.choice(JA_CATEGORIES)
                    styles = rng.sample(JA_STYLES, k=min(args.per_request, len(JA_STYLES)))
                    ex = rng.sample(examples, k=min(3, len(examples))) if examples else []
                    meta = ja_meta(cat, styles, ex)
                    meta_info = {"category": cat, "styles": styles}
                    context = ""
                payload = {"messages": [{"role": "user",
                                         "content": meta + args.no_think_hint}],
                           "max_tokens": args.max_tokens, "stream": False,
                           "temperature": args.temp, "top_p": args.top_p,
                           "seed": args.seed + req_no}
                t0 = time.time()
                try:
                    r = http_json(base + "/v1/chat/completions", payload,
                                  timeout=args.req_timeout)
                    content = r["choices"][0]["message"]["content"]
                    usage = r.get("usage") or {}
                except Exception as e:      # noqa: BLE001
                    content, usage = None, {}
                    print(f"[prompt-gen] request {req_no} failed: {e}", flush=True)
                secs = round(time.time() - t0, 2)
                visible, thought = (strip_thinking(content) if content is not None
                                    else (None, False))
                items = parse_array(visible) if visible else None
                base_rec = {"req": req_no, "domain": dom, "secs": secs,
                            "thinking": thought,
                            "completion_tokens": usage.get("completion_tokens"),
                            **meta_info}
                if not items:
                    why = ("request_failed" if content is None else
                           "thinking_unclosed" if visible is None else "unparseable")
                    log.write(json.dumps({**base_rec, "item": None, "reject": why,
                                          "raw": (content or "")[:2000]},
                                         ensure_ascii=False) + "\n")
                else:
                    for k, it in enumerate(items):
                        req_text = clean_item(it)
                        why = reject_reason(req_text, dom)
                        rec = {**base_rec, "item": k, "request": req_text,
                               "text": context + req_text, "reject": why}
                        log.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        if why is None:
                            todo[dom] = max(0, todo[dom] - 1)
                log.flush()
                req_no += 1
                print(f"[prompt-gen] req {req_no} {dom}: "
                      f"{len(items or [])} item(s) in {secs}s; to go {todo}",
                      flush=True)
    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    return 0


# --------------------------------------------------------------------------- #
# Build corpus
# --------------------------------------------------------------------------- #


def build(args) -> int:
    out = Path(args.out)
    raw = load_raw(out / RAW_NAME)
    if not raw:
        raise SystemExit(f"{out / RAW_NAME}: nothing generated yet")
    reasons: dict[str, int] = {}
    good = []
    for r in raw:
        if r.get("reject") is not None:
            reasons[r["reject"]] = reasons.get(r["reject"], 0) + 1
        elif r.get("request"):
            good.append(r)
    seen: set[str] = set()
    exact = []
    for r in good:
        key = re.sub(r"\s+", " ", r["request"].strip().lower())
        if key in seen:
            continue
        seen.add(key)
        exact.append(r)
    kept, near = near_dedup(exact, args.near_threshold)
    docs = []
    for r in kept:
        doc_id = hashlib.sha256(r["text"].encode("utf-8")).hexdigest()[:16]
        docs.append({"doc_id": doc_id, "domain": r["domain"],
                     "src": (f"{r.get('repo')}/{r.get('path')}"
                             if r["domain"] == "code_agent"
                             else r.get("category")),
                     "n_chars": len(r["text"]),
                     "approx_tokens": approx_tokens(r["text"]),
                     "text": r["text"]})
    by_dom: dict[str, list[dict]] = {}
    for d in docs:
        by_dom.setdefault(d["domain"], []).append(d)
    train, eval_ = [], []
    for dom in sorted(by_dom):
        pool = sorted(by_dom[dom], key=lambda d: d["doc_id"])
        random.Random(subseed(args.seed, "split", dom)).shuffle(pool)
        n_eval = int(round(len(pool) * args.eval_ratio))
        if args.eval_ratio > 0 and len(pool) >= 2:
            n_eval = max(1, n_eval)
        eval_ += pool[:n_eval]
        train += pool[n_eval:]
    for name, rows in (("corpus_train.jsonl", train), ("corpus_eval.jsonl", eval_)):
        (out / name).write_text("".join(json.dumps(d, ensure_ascii=False) + "\n"
                                        for d in rows), encoding="utf-8")
    n_req = len({r.get("req") for r in raw})
    think = sum(1 for r in raw if r.get("thinking") and r.get("item") in (0, None))
    stats = {
        "requests": n_req,
        "requests_with_thinking": think,
        "raw_items": sum(1 for r in raw if r.get("item") is not None),
        "rejected": reasons,
        "exact_dupes": len(good) - len(exact),
        "near_dupes": near,
        "train": {d: sum(1 for x in train if x["domain"] == d) for d in by_dom},
        "eval": {d: sum(1 for x in eval_ if x["domain"] == d) for d in by_dom},
        "approx_prompt_tokens": sum(d["approx_tokens"] for d in docs),
        "mean_secs_per_request": round(
            sum(r.get("secs", 0) for r in raw if r.get("item") in (0, None))
            / max(1, n_req), 2),
    }
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2)
                                    + "\n", encoding="utf-8")
    lines = ["# DFly2 prompt preview", "",
             f"train {stats['train']} / eval {stats['eval']}, "
             f"rejected {reasons}, exact dupes {stats['exact_dupes']}, "
             f"near dupes {near}", ""]
    for dom in sorted(by_dom):
        lines.append(f"## {dom}")
        pool = list(by_dom[dom])
        random.Random(subseed(args.seed, "preview", dom)).shuffle(pool)
        src_of = {d["doc_id"]: d for d in pool}
        for d in pool[:args.preview]:
            req = next((r["request"] for r in kept
                        if hashlib.sha256(r["text"].encode()).hexdigest()[:16]
                        == d["doc_id"]), d["text"])
            lines.append(f"- [{src_of[d['doc_id']]['src']}] {req}")
        lines.append("")
    (out / "preview.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[prompt-gen] corpus: train {len(train)}, eval {len(eval_)} "
          f"-> {out}/corpus_train.jsonl, corpus_eval.jsonl; read preview.md",
          flush=True)
    return 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--build-only", action="store_true",
                   help="skip generation; rebuild corpus from prompts_raw.jsonl")
    p.add_argument("--no-build", action="store_true",
                   help="generate only")
    p.add_argument("--uka", default="uka")
    p.add_argument("--model", default=None, help="model dir for uka -m")
    p.add_argument("--exl3", default=None)
    p.add_argument("--kv-int8", action="store_true")
    p.add_argument("--attach", action="store_true",
                   help="use an already-running uka --serve (needs --port)")
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--max-seq", type=int, default=8192)
    p.add_argument("--uka-extra", default=None)
    p.add_argument("--repo", action="append", default=[],
                   help="git repository whose tracked source files seed "
                        "code_agent prompts (repeatable)")
    p.add_argument("--ja-examples", default=None,
                   help="file with example Japanese messages, one per line")
    p.add_argument("--total", type=int, default=200,
                   help="accepted prompts to collect (before dedup)")
    p.add_argument("--mix", default=None,
                   help="domain weights, e.g. code_agent=0.6,ja_chat=0.4")
    p.add_argument("--per-request", type=int, default=4,
                   help="prompts requested per generation call")
    p.add_argument("--code-ja-ratio", type=float, default=0.6,
                   help="share of code_agent requests written in Japanese")
    p.add_argument("--max-file-chars", type=int, default=4000)
    p.add_argument("--max-file-bytes", type=int, default=200_000)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--temp", type=float, default=0.9)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-think-hint", default=" /no_think",
                   help="appended to every meta prompt ('' to disable)")
    p.add_argument("--load-timeout", type=float, default=900.0)
    p.add_argument("--req-timeout", type=float, default=600.0)
    p.add_argument("--stop-file", default=None)
    p.add_argument("--eval-ratio", type=float, default=0.05)
    p.add_argument("--near-threshold", type=float, default=0.7)
    p.add_argument("--preview", type=int, default=20)
    return p.parse_args(argv)


def main(argv=None) -> int:
    signal.signal(signal.SIGTERM, _sigterm)
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, _sigterm)
    args = parse_args(argv)
    if args.attach and args.port is None:
        raise SystemExit("--attach requires --port")
    if not args.build_only:
        if not args.attach and not args.model:
            raise SystemExit("--model is required unless --attach or --build-only")
        rc = generate(args)
        if rc != 0:
            return rc
    if not args.no_build:
        return build(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
