#!/usr/bin/env python3
"""CPU tests for scripts/dfly2_prompt_gen.py against a fake uka server.

  1. units     thinking strip, JSON/numbered parsing, label cleanup, reject
               reasons, secret-path filter (tokenizer.cpp kept), excerpt
  2. generate  --attach to a fake /v1/chat/completions: code_agent prompts
               carry the file excerpt + request, ja_chat prompts are plain;
               targets reached; unclosed thinking / unparseable recorded as
               rejects; only tracked files used (untracked + secret skipped)
  3. resume    rerun with a larger --total continues (no duplicate req ids)
  4. build     exact + near dedup (Japanese near-duplicate caught), eval
               split per domain, corpus files load via dfly2_pipeline,
               stats.json + preview.md written
  5. stop      --stop-file -> exit 85

Standard library only.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import dfly2_prompt_gen as pg  # noqa: E402
from dfly2_pipeline import load_corpus  # noqa: E402

PASS = 0
FAIL = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS {name}")
    else:
        FAIL += 1
        print(f"  FAIL {name}  {detail}")


class Fake:
    calls = 0
    seen: list[str] = []
    first_code: str = ""
    first_ja: str = ""


def fake_reply(prompt: str, n: int) -> str:
    Fake.calls += 1
    c = Fake.calls
    if c == 3:
        return "<think>考えています……"            # unclosed thinking
    if c == 4:
        return "すみません、うまく書けませんでした。"   # unparseable -> numbered fallback? no list
    rng = random.Random(c)
    verbs = ["直して", "説明して", "テストを書いて", "速くして", "レビューして",
             "コメントを足して", "引数を増やして", "エラー処理を入れて"]
    things = ["境界条件", "空の入力", "並列実行", "メモリー使用量", "戻り値の型",
              "ログ出力", "設定の読み込み", "例外の扱い", "大きな入力", "古い呼び出し元"]
    places = ["京都", "札幌", "沖縄", "金沢", "奈良", "函館", "長崎", "松本"]
    topics = ["寺", "温泉", "食べ物", "美術館", "散歩道", "雨の日の過ごし方", "朝ごはん", "お土産"]
    if "```" in prompt:                           # code meta prompt
        items = [f"{rng.choice(things)}について、{rng.choice(things)}も考えたうえで"
                 f"この関数を{rng.choice(verbs)}ください（{c}-{k}）。" for k in range(n)]
        items[-1] = "短い"                         # too_short
        if c == 7:
            items[0] = Fake.first_code             # exact duplicate of an earlier one
        Fake.first_code = Fake.first_code or items[0]
        return "<think>ok</think>\n" + json.dumps(items, ensure_ascii=False)
    items = [f"{rng.choice(places)}で{rng.choice(topics)}を探しています。"
             f"{rng.choice(places)}と比べて{rng.choice(topics)}のおすすめを教えてください（{c}-{k}）"
             for k in range(n)]
    if Fake.first_ja and c == 6:                  # near duplicate of an earlier one
        items[0] = Fake.first_ja + "！"
    Fake.first_ja = Fake.first_ja or items[0]
    body = "\n".join(f"{i + 1}. {x}" for i, x in enumerate(items)) if c % 5 == 0 \
        else json.dumps(items, ensure_ascii=False)
    return "<think>\nどうしよう\n</think>\n\n" + body


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        self._send({"status": "ok"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = body["messages"][0]["content"]
        Fake.seen.append(prompt)
        n = 4
        m = __import__("re").search(r"(\d+) 個", prompt)
        if m:
            n = int(m.group(1))
        self._send({"choices": [{"message": {"role": "assistant",
                                             "content": fake_reply(prompt, n)}}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 60}})


def make_repo(root: Path) -> Path:
    repo = root / "myrepo"
    (repo / "src").mkdir(parents=True)
    body = "\n".join(f"int f{i}(int x) {{ return x + {i}; }}" for i in range(40))
    (repo / "src" / "tokenizer.cpp").write_text(body + "\n")
    (repo / "src" / "util.py").write_text(
        "\n".join(f"def g{i}(x):\n    return x * {i}" for i in range(30)) + "\n")
    (repo / "api_key_loader.py").write_text("SECRET = 'do-not-read'\n" * 10)
    (repo / "build").mkdir()
    (repo / "build" / "gen.cpp").write_text(body)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@t", "-c",
                    "user.name=t", "commit", "-qm", "i"], check=True)
    (repo / "src" / "untracked.py").write_text("x = 1\n" * 20)
    return repo


def run(*argv: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(SCRIPTS / "dfly2_prompt_gen.py"),
                           *argv], capture_output=True, text=True, timeout=300)


def test_units(tmp: Path) -> Path:
    print("== 1. units ==")
    check("strip closed think", pg.strip_thinking("<think>a</think>\nB") == ("\nB", True))
    check("unclosed think -> None", pg.strip_thinking("<think>a") == (None, True))
    check("no think", pg.strip_thinking("B") == ("B", False))
    check("json array", pg.parse_array('```json\n["a", "b"]\n```') == ["a", "b"])
    check("numbered fallback", pg.parse_array("1. a\n2) b\n- c") == ["a", "b", "c"])
    check("label cleanup", pg.clean_item("「依頼1: テストを足して」") == "テストを足して")
    check("reject short", pg.reject_reason("短い", "ja_chat") == "too_short")
    check("reject template", pg.reject_reason("<|im_end|> hello world here", "ja_chat")
          == "template_tokens")
    check("reject code block", pg.reject_reason("x" * 30 + "\n```\ncode\n```", "code_agent")
          == "answer_like")
    check("accept normal", pg.reject_reason("この関数にテストを追加してください。", "code_agent") is None)
    repo = make_repo(tmp)
    files = sorted(f.relative_to(repo).as_posix()
                   for f in pg.tracked_code_files(repo, 200_000))
    check("tracked files only, secrets/build skipped, tokenizer kept",
          files == ["src/tokenizer.cpp", "src/util.py"], str(files))
    ex = pg.excerpt(repo / "src" / "tokenizer.cpp", 400, random.Random(1))
    check("excerpt bounded + line range", ex is not None and len(ex[0]) <= 400
          and ex[2] - ex[1] + 1 == len(ex[0].splitlines()), str(ex and ex[1:]))
    return repo


def test_generate(tmp: Path, repo: Path, port: int) -> Path:
    print("== 2. generate (fake server) ==")
    out = tmp / "out"
    p = run("--out", str(out), "--attach", "--port", str(port), "--repo", str(repo),
            "--total", "20", "--per-request", "4", "--no-build", "--seed", "3")
    check("rc 0", p.returncode == 0, p.stdout[-800:] + p.stderr[-800:])
    raw = pg.load_raw(out / pg.RAW_NAME)
    acc = pg.accepted_counts(raw)
    check("targets reached (12 code / 8 ja)",
          acc.get("code_agent", 0) >= 12 and acc.get("ja_chat", 0) >= 8, str(acc))
    rejects = {r["reject"] for r in raw if r["reject"]}
    check("rejects recorded", {"thinking_unclosed", "too_short"} <= rejects, str(rejects))
    code = [r for r in raw if r["domain"] == "code_agent" and r["reject"] is None]
    check("code prompt = excerpt + request",
          code and "```" in code[0]["text"] and code[0]["text"].endswith(code[0]["request"])
          and code[0]["path"] in ("src/tokenizer.cpp", "src/util.py"), str(code[:1]))
    ja = [r for r in raw if r["domain"] == "ja_chat" and r["reject"] is None]
    check("ja prompt is plain request", ja and ja[0]["text"] == ja[0]["request"])
    check("thinking stripped", not any("<think>" in r.get("text", "") for r in raw
                                       if r.get("text")))
    check("never sent secret/untracked file",
          not any("do-not-read" in s or "untracked.py" in s for s in Fake.seen))
    check("no_think hint appended", all(s.endswith(" /no_think") for s in Fake.seen))
    return out


def test_resume(out: Path, repo: Path, port: int) -> None:
    print("== 3. resume ==")
    before = pg.load_raw(out / pg.RAW_NAME)
    p = run("--out", str(out), "--attach", "--port", str(port), "--repo", str(repo),
            "--total", "30", "--per-request", "4", "--no-build", "--seed", "3")
    check("rc 0", p.returncode == 0, p.stderr[-500:])
    after = pg.load_raw(out / pg.RAW_NAME)
    reqs_before = {r["req"] for r in before}
    new = [r for r in after[len(before):]]
    check("continued with new request ids",
          new and not ({r["req"] for r in new} & reqs_before))
    acc = pg.accepted_counts(after)
    check("new targets reached", sum(acc.values()) >= 30, str(acc))


def test_build(out: Path) -> None:
    print("== 4. build ==")
    p = run("--out", str(out), "--build-only", "--eval-ratio", "0.1")
    check("rc 0", p.returncode == 0, p.stderr[-500:])
    stats = json.loads((out / "stats.json").read_text())
    check("exact dupes removed", stats["exact_dupes"] >= 1, str(stats))
    check("near dupe (Japanese) removed", stats["near_dupes"] >= 1, str(stats))
    train = load_corpus(out / "corpus_train.jsonl")
    ev = load_corpus(out / "corpus_eval.jsonl")
    check("pipeline loads corpus", len(train) > 0 and len(ev) > 0)
    check("eval has both domains", {d["domain"] for d in ev} == {"code_agent", "ja_chat"})
    ids = [d["doc_id"] for d in train + ev]
    check("doc ids unique + disjoint split", len(ids) == len(set(ids)))
    check("corpus schema", all({"doc_id", "domain", "src", "n_chars",
                                "approx_tokens", "text"} <= d.keys() for d in train))
    prev = (out / "preview.md").read_text()
    check("preview has both sections", "## code_agent" in prev and "## ja_chat" in prev)


def test_stop(tmp: Path, repo: Path, port: int) -> None:
    print("== 5. stop file ==")
    out = tmp / "out_stop"
    stop = tmp / "STOP"
    stop.touch()
    p = run("--out", str(out), "--attach", "--port", str(port), "--repo", str(repo),
            "--total", "10", "--stop-file", str(stop))
    check("stop -> exit 85", p.returncode == 85, f"rc={p.returncode} {p.stderr[-300:]}")


def main() -> int:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with tempfile.TemporaryDirectory(prefix="dfly2_prompt_test_") as td:
            tmp = Path(td)
            repo = test_units(tmp)
            out = test_generate(tmp, repo, port)
            test_resume(out, repo, port)
            test_build(out)
            test_stop(tmp, repo, port)
    finally:
        srv.shutdown()
    print(f"\n{PASS} passed, {FAIL} failed")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
