#!/usr/bin/env python3
"""CPU test for the DFly2 P3 corpus prep + pipeline driver.

Standard library only (no numpy/torch needed). Builds a synthetic 5-domain
corpus on disk (code / agent / tech_docs / japanese / general_math, including
planted exact and near duplicates), then verifies scripts/dfly2_corpus_prep.py:

  1. dedup       SHA-256 exact + MinHash near-duplicate removal
  2. mix         per-domain ratio quotas for the stage budget
  3. split       deterministic domain-stratified train/eval; train n eval = {}
  4. slice       S0 token-budget prefix; S0 is a prefix of S1
  5. determinism identical inputs -> byte-identical outputs
  6. renorm      missing domains produce warnings + renormalized mix
  7. pipeline    dfly2_pipeline.py --dry-run plan (+ --gpu-run wrapping)
                 and the eval-summary step over a synthetic metrics.jsonl
"""

from __future__ import annotations

import json
import random
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
import dfly2_corpus_prep as cp   # noqa: E402

DOC_CHARS = 1200
EVAL_RATIO = 0.2
VOCAB = [f"w{i:04d}" for i in range(5000)]


def words(rng: random.Random, n: int) -> list[str]:
    return rng.sample(VOCAB, n)


def doc_text(rng: random.Random, n_words: int = 290) -> str:
    """~1200-char unique doc: two paragraphs of random words."""
    ws = words(rng, n_words)
    mid = n_words // 2
    return " ".join(ws[:mid]) + "\n\n" + " ".join(ws[mid:])


def build_corpus(root: Path) -> dict:
    """Returns per-domain expected unique doc counts."""
    rng = random.Random(1234)
    counts = {"code": 14, "agent": 12, "tech_docs": 10,
              "japanese": 8, "general_math": 8}
    src = root / "srcs"

    code_dir = src / "code"
    code_dir.mkdir(parents=True)
    for i in range(counts["code"]):
        (code_dir / f"mod_{i:02d}.py").write_text(
            "def entry_%d():\n    # %s\n    return 0\n" % (i, doc_text(rng)),
            encoding="utf-8")
    # planted exact duplicate (same body, different filename)
    exact_src = code_dir / "mod_00.py"
    (code_dir / "mod_dup.py").write_text(exact_src.read_text(), encoding="utf-8")
    # planted near duplicate: mod_01 with ~2.5% of words changed
    base = (code_dir / "mod_01.py").read_text().split(" ")
    for j in range(0, len(base), 40):
        base[j] = "nearword"
    (code_dir / "mod_near.py").write_text(" ".join(base), encoding="utf-8")

    agent = src / "traces.jsonl"
    with open(agent, "w", encoding="utf-8") as f:
        for i in range(counts["agent"]):
            f.write(json.dumps({"messages": [
                {"role": "user", "content": doc_text(rng, 140)},
                {"role": "assistant", "content": doc_text(rng, 140)}]},
                ensure_ascii=False) + "\n")

    docs_dir = src / "docs"
    docs_dir.mkdir()
    for i in range(counts["tech_docs"]):
        (docs_dir / f"guide_{i:02d}.md").write_text(
            f"# Guide {i}\n\n{doc_text(rng)}\n", encoding="utf-8")

    jp_dir = src / "jp"
    jp_dir.mkdir()
    for i in range(counts["japanese"]):
        body = "".join(f"これは日本語の文書{i}の段落{k}です。" * 8
                       for k in range(4))
        (jp_dir / f"jp_{i:02d}.txt").write_text(body, encoding="utf-8")

    math_dir = src / "math"
    math_dir.mkdir()
    for i in range(counts["general_math"]):
        (math_dir / f"prob_{i:02d}.txt").write_text(
            f"$$ x_{i} = \\frac{{{i}}}{{2}} + \\sqrt{{y}} $$\n\n{doc_text(rng)}\n",
            encoding="utf-8")
    return counts


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip()]


def run_prep(out: Path, *extra: str, srcs: Path | None = None) -> dict:
    argv = ["--src", str(srcs or out / "srcs"), "--out", str(out / "corpus"),
            "--eval-ratio", str(EVAL_RATIO), "--seed", "7",
            "--stages", "s0,s1"] + list(extra)
    rc = cp.main(argv)
    assert rc == 0
    return json.loads((out / "corpus" / "stats.json").read_text())


def test_full_prep(root: Path) -> None:
    counts = build_corpus(root)
    stats = run_prep(root)
    dd = stats["dedup"]
    assert dd["exact_removed"] == 1, dd
    assert dd["near_removed"] == 1, dd
    assert dd["unique_docs"] == sum(counts.values()), dd

    corpus = root / "corpus"
    tr0 = load_jsonl(corpus / "corpus_train_s0.jsonl")
    ev0 = load_jsonl(corpus / "corpus_eval_s0.jsonl")
    tr1 = load_jsonl(corpus / "corpus_train_s1.jsonl")

    assert tr0 and ev0 and tr1
    # train n eval = {} (disjoint by doc_id)
    tr_ids = {d["doc_id"] for d in tr0}
    ev_ids = {d["doc_id"] for d in ev0}
    assert tr_ids.isdisjoint(ev_ids), "train/eval overlap"
    # all 5 domains present in the train mix
    doms = {d["domain"] for d in tr0}
    assert doms == set(cp.DOMAINS), doms
    # S0 approx-token slice ~within one doc of the 10K budget
    tok0 = sum(d["approx_tokens"] for d in tr0)
    assert cp.STAGE_TOKENS["s0"] <= tok0 <= cp.STAGE_TOKENS["s0"] + 400, tok0
    # S0 is a strict prefix of S1
    ids1 = [d["doc_id"] for d in tr1]
    assert [d["doc_id"] for d in tr0] == ids1[:len(tr0)]
    assert len(tr1) > len(tr0)
    # rough domain-ratio check against the default mix (char ratios)
    rep = stats["stages"]["s0"]["train"]["by_domain"]
    assert 0.20 <= rep["code"]["ratio"] <= 0.55, rep
    assert 0.10 <= rep["agent"]["ratio"] <= 0.40, rep
    for small in ("japanese", "general_math"):
        assert rep[small]["ratio"] <= 0.22, rep
    # stats.json completeness
    for key in ("seed", "eval_ratio", "mix_requested", "dedup", "pools",
                    "stages", "warnings"):
        assert key in stats

    # mix quotas actually bind when the pool exceeds the budget: the 120-doc
    # pool (12K tokens) is cut to ~10K with renormalized domain shares
    # (code/agent/tech_docs -> 5000/3125/1875 quotas, +-one 100-tok doc)
    pool = [{"doc_id": f"{d}{i}", "domain": d, "approx_tokens": 100,
             "n_chars": 400, "text": "x", "src": "u"}
            for d, n in (("code", 60), ("agent", 40), ("tech_docs", 20))
            for i in range(n)]
    warns: list[str] = []
    sel = cp.mix_select(pool, 10_000, dict(cp.DEFAULT_MIX), 0, warns)
    acc: dict[str, int] = {}
    for x in sel:
        acc[x["domain"]] = acc.get(x["domain"], 0) + x["approx_tokens"]
    assert len(sel) < len(pool)
    assert acc["code"] <= 5100 and acc["agent"] <= 3300 \
        and acc["tech_docs"] <= 2000, acc
    assert sum(acc.values()) >= 9900
    assert any("japanese" in w for w in warns)
    print(f"[PASS] full_prep: dedup {dd['input_docs']}->{dd['unique_docs']}, "
          f"s0 train {len(tr0)} docs / {tok0} tok, eval {len(ev0)} docs, "
          f"train n eval = 0, mix quotas bind")


def test_determinism(root: Path) -> None:
    srcs = root / "det_srcs"
    a, b = root / "det_a", root / "det_b"
    srcs.mkdir(parents=True)
    rng = random.Random(99)
    for i in range(6):
        (srcs / f"f{i}.txt").write_text(doc_text(rng), encoding="utf-8")
    (srcs / "jp.txt").write_text("同じ日本語の文書です。" * 20,
                                 encoding="utf-8")
    run_prep(a, srcs=srcs)
    run_prep(b, srcs=srcs)
    for name in ("corpus_train_s0.jsonl", "corpus_eval_s0.jsonl", "stats.json"):
        pa = a / "corpus" / name
        pb = b / "corpus" / name
        if pa.exists() or pb.exists():
            assert pa.read_bytes() == pb.read_bytes(), name
    print("[PASS] determinism: repeated prep produces byte-identical outputs")


def test_renorm_warning(root: Path) -> None:
    d = root / "renorm"
    (d / "srcs").mkdir(parents=True)
    rng = random.Random(5)
    for i in range(8):
        (d / "srcs" / f"c{i}.py").write_text(doc_text(rng), encoding="utf-8")
        (d / "srcs" / f"j{i}.txt").write_text(
            f"日本語の確認文書{i}です。" * 30, encoding="utf-8")
    stats = run_prep(d)
    joined = "\n".join(stats["warnings"])
    for missing in ("agent", "tech_docs", "general_math"):
        assert missing in joined, joined
    rep = stats["stages"]["s0"]["train"]["by_domain"]
    assert set(rep) == {"code", "japanese"}
    total = sum(e["ratio"] for e in rep.values())
    assert abs(total - 1.0) < 1e-6
    print("[PASS] renorm: missing domains warned + ratios renormalized")


def test_pipeline(root: Path) -> None:
    d = root / "pipe"
    counts = build_corpus(d)
    del counts
    run_prep(d)
    corpus = d / "corpus" / "corpus_train_s0.jsonl"
    pipe = SCRIPTS / "dfly2_pipeline.py"

    base = [sys.executable, str(pipe), "--corpus", str(corpus),
            "--export-dir", str(d / "exp"), "--save-dir", str(d / "ck"),
            "--stage", "s0", "--model", "/nonexistent-model", "--dry-run"]
    r = subprocess.run(base, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-1000:]
    out = r.stdout
    assert "dry-run" in out and "dfly2_export_session.py" in out
    assert "dfly2_train.py" in out and "MiB" in out
    assert "gpu-run all" not in out
    r2 = subprocess.run(base + ["--gpu-run", "all"], capture_output=True,
                        text=True, timeout=120)
    assert r2.returncode == 0, r2.stderr[-1000:]
    command = next(line.split("cmd: ", 1)[1] for line in r2.stdout.splitlines()
                   if line.strip().startswith("cmd: "))
    wrapped = shlex.split(command)
    assert wrapped[:2] == ["gpu-run", "all"], wrapped
    launch = wrapped.index("--") + 1
    assert wrapped[launch:launch + 2] == [
        sys.executable, str(SCRIPTS / "dfly2_export_session.py")], wrapped

    legacy = subprocess.run(base + ["--export-mode", "per-doc"],
                            capture_output=True, text=True, timeout=120)
    assert legacy.returncode == 0, legacy.stderr[-1000:]
    assert "--export-dfly2" in legacy.stdout

    # eval-summary step over a synthetic metrics.jsonl (no dry-run)
    ck = d / "ck"
    ck.mkdir(parents=True, exist_ok=True)
    with open(ck / "metrics.jsonl", "w") as f:
        for i in range(3):
            f.write(json.dumps({"step": i + 1, "tokens": (i + 1) * 24,
                                "loss": 2.0 - i * 0.5, "lr": 1e-4,
                                "grad_norm": 1.0, "tok_s": 100.0,
                                "top1": [0.1] * 5, "top5": [0.2] * 5}) + "\n")
    r3 = subprocess.run(
        [sys.executable, str(pipe), "--corpus", str(corpus),
         "--export-dir", str(d / "exp"), "--save-dir", str(ck),
         "--stage", "s0", "--model", "/nonexistent-model",
         "--steps", "eval"], capture_output=True, text=True, timeout=120)
    assert r3.returncode == 0, r3.stderr[-1000:]
    summ = json.loads((ck / "eval_summary.json").read_text())
    assert summ["steps"] == 3 and summ["final_loss"] == 1.0
    print("[PASS] pipeline: --dry-run plan ok, --gpu-run wrapping, eval summary")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="dfly2_corpus_test_") as td:
        root = Path(td)
        for fn in (test_full_prep, test_determinism, test_renorm_warning,
                   test_pipeline):
            fn(root)
    print("\nALL PASS (4 test groups)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
