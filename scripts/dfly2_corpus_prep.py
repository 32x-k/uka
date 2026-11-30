#!/usr/bin/env python3
"""DFly2 local-distillation corpus preparation (P3).

Builds the prompt/document corpus that scripts/dfly2_pipeline.py feeds to
`uka --export-dfly2` (P1 teacher export). Pure standard library.

Pipeline:
  1. ingest   --src PATH[=DOMAIN] files/dirs (code, docs, text, JSONL)
  2. dedup    SHA-256 exact match + MinHash/LSH near-duplicate removal
  3. split    deterministic domain-stratified train / held-out eval pools
              (--eval-ratio, --seed; train and eval are disjoint by doc_id)
  4. mix      domain-ratio mixing (default code 40 / agent 25 / tech_docs 15 /
              japanese 10 / general_math 10); missing or short domains are
              renormalized over what is present, with warnings
  5. slice    per-stage token-budget prefixes (s0 ~10K, s1 ~100K, s2 ~1M
              approx tokens = chars/4); s0 is a prefix of s1 is a prefix of s2
  6. report   stats.json (unique docs, domain ratios, char/approx-token
              counts, dedup counts, warnings)

Output (in --out DIR):
  corpus_train_<stage>.jsonl, corpus_eval_<stage>.jsonl, stats.json
Record schema:
  {"doc_id", "domain", "src", "n_chars", "approx_tokens", "text"}

Example:
    python3 scripts/dfly2_corpus_prep.py \
        --src ./src=code --src ./docs=tech_docs --src ./traces.jsonl=agent \
        --out corpus_out --stages s0,s1 --seed 1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

DOMAINS = ("code", "agent", "tech_docs", "japanese", "general_math")
DEFAULT_MIX = {"code": 0.40, "agent": 0.25, "tech_docs": 0.15,
               "japanese": 0.10, "general_math": 0.10}
STAGE_TOKENS = {"s0": 10_000, "s1": 100_000, "s2": 1_000_000}
CHARS_PER_TOKEN = 4.0

CODE_EXTS = {".py", ".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp",
             ".hip", ".cu", ".rs", ".go", ".ts", ".tsx", ".js", ".jsx",
             ".java", ".sh", ".cmake", ".toml", ".yaml", ".yml"}
TEXT_EXTS = CODE_EXTS | {".txt", ".md", ".rst", ".json", ".jsonl", ".csv"}
MAX_FILE_BYTES = 16 * 1024 * 1024

_WORD_RE = re.compile(r"\w+")
_JP_RE = re.compile(r"[぀-ヿ一-鿿]")
_MATH_RE = re.compile(r"\$\$|\\frac|\\sqrt|\\sum|\\int|\\theorem|∀|∃")
SHINGLE_N = 5
MH_PERMS = 64
MH_BANDS = 16
MH_PRIME = (1 << 61) - 1
# Fixed MinHash permutation coefficients: dedup must be reproducible across
# runs and independent of --seed (which governs split/order only).
_A = tuple(2 * i + 3 for i in range(MH_PERMS))
_B = tuple((i * i * 2654435761 + 12345) % MH_PRIME for i in range(MH_PERMS))


def approx_tokens(text: str) -> int:
    return max(1, int(len(text) / CHARS_PER_TOKEN))


def normalize_text(text: str) -> str:
    lines = [ln.rstrip() for ln in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    return "\n".join(lines).strip("\n")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def japanese_ratio(text: str) -> float:
    sample = text[:4000]
    if not sample:
        return 0.0
    return len(_JP_RE.findall(sample)) / len(sample)


def classify_domain(path: Path, text: str, hint: str | None,
                    jsonl_domain: str | None = None) -> str:
    """explicit hint > jsonl 'domain' field > structural heuristics."""
    for d in (hint, jsonl_domain):
        if d in DOMAINS:
            return d
    if "math" in path.name.lower() or _MATH_RE.search(text[:8000]):
        return "general_math"
    if japanese_ratio(text) > 0.08:
        return "japanese"
    if path.suffix.lower() in CODE_EXTS or path.name == "CMakeLists.txt":
        return "code"
    return "tech_docs"


def chunk_text(text: str, max_chars: int) -> list[str]:
    """Split normalized text into <=max_chars chunks on blank-line, then
    single-line, then hard boundaries."""
    paras = text.split("\n\n")
    chunks, cur = [], ""
    for p in paras:
        cand = p if not cur else cur + "\n\n" + p
        if len(cand) <= max_chars:
            cur = cand
            continue
        if cur:
            chunks.append(cur)
        while len(p) > max_chars:
            cut = p.rfind("\n", 0, max_chars)
            if cut <= 0:
                cut = max_chars
            chunks.append(p[:cut])
            p = p[cut:].lstrip("\n")
        cur = p
    if cur:
        chunks.append(cur)
    return [c for c in chunks if c.strip()]


def iter_source_files(src: Path) -> list[Path]:
    if src.is_file():
        return [src]
    out = []
    for p in sorted(src.rglob("*")):
        if not p.is_file():
            continue
        if any(part.startswith(".") for part in p.relative_to(src).parts):
            continue
        if p.suffix.lower() in TEXT_EXTS or p.name == "CMakeLists.txt":
            out.append(p)
    return out


def read_documents(src: Path, domain_hint: str | None, doc_chars: int,
                   warnings: list[str]) -> list[dict]:
    docs = []
    for f in iter_source_files(src):
        if f.stat().st_size > MAX_FILE_BYTES:
            warnings.append(f"skipped oversized file {f} "
                            f"({f.stat().st_size} bytes > {MAX_FILE_BYTES})")
            continue
        try:
            raw = f.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError) as e:
            warnings.append(f"skipped unreadable file {f}: {e}")
            continue
        if f.suffix.lower() == ".jsonl":
            for ln_no, line in enumerate(raw.splitlines()):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    obj = None
                if isinstance(obj, dict):
                    text = obj.get("text")
                    if text is None:
                        parts = [obj.get(k) for k in ("prompt", "completion",
                                                     "response", "content")
                                 if isinstance(obj.get(k), str)]
                        if not parts and isinstance(obj.get("messages"), list):
                            parts = [str(m.get("content", ""))
                                     for m in obj["messages"]
                                     if isinstance(m, dict)]
                        text = "\n".join(parts)
                    if not isinstance(text, str) or not text.strip():
                        continue
                    jdom = obj.get("domain") if isinstance(obj.get("domain"), str) else None
                    keys = set(obj)
                    if jdom is None and keys & {"messages", "tool_calls", "tools", "trace"}:
                        jdom = "agent"
                else:
                    text, jdom = line, None
                text = normalize_text(text)
                for ci, chunk in enumerate(chunk_text(text, doc_chars)):
                    docs.append({"text": chunk,
                                 "domain": classify_domain(f, chunk, domain_hint, jdom),
                                 "src": f"{f}:{ln_no}#{ci}"})
        else:
            text = normalize_text(raw)
            for ci, chunk in enumerate(chunk_text(text, doc_chars)):
                docs.append({"text": chunk,
                             "domain": classify_domain(f, chunk, domain_hint),
                             "src": f"{f}#{ci}"})
    return docs


# --------------------------------------------------------------------------- #
# Dedup
# --------------------------------------------------------------------------- #


def shingle_hashes(text: str) -> set[int]:
    words = _WORD_RE.findall(text.lower())
    if len(words) < SHINGLE_N:
        words = words or [""]
        return {int.from_bytes(hashlib.md5(" ".join(words).encode()).digest()[:8],
                               "little")}
    out = set()
    for i in range(len(words) - SHINGLE_N + 1):
        h = hashlib.md5(" ".join(words[i:i + SHINGLE_N]).encode()).digest()
        out.add(int.from_bytes(h[:8], "little"))
    return out


def minhash_sig(shingles: set[int]) -> list[int]:
    sig = []
    for a, b in zip(_A, _B):
        sig.append(min(((a * h + b) % MH_PRIME) for h in shingles))
    return sig


def dedup(docs: list[dict], near_threshold: float | None,
          warnings: list[str]) -> tuple[list[dict], dict]:
    """Exact SHA-256 dedup, then MinHash-LSH near-dedup against kept docs."""
    seen_hash: dict[str, int] = {}
    kept: list[dict] = []
    exact_removed = 0
    for d in docs:
        h = sha256_text(d["text"])
        d["doc_id"] = h[:16]
        if h in seen_hash:
            exact_removed += 1
            continue
        seen_hash[h] = len(kept)
        kept.append(d)

    near_removed = 0
    if near_threshold is not None:
        band_rows = MH_PERMS // MH_BANDS
        buckets: dict[tuple, list[int]] = {}
        final: list[dict] = []
        shingles_of: list[set[int]] = []
        for d in kept:
            sh = shingle_hashes(d["text"])
            sig = minhash_sig(sh)
            cands: set[int] = set()
            for bi in range(MH_BANDS):
                key = (bi, tuple(sig[bi * band_rows:(bi + 1) * band_rows]))
                cands.update(buckets.get(key, ()))
            dup = False
            for ci in cands:
                inter = len(sh & shingles_of[ci])
                if inter and inter / len(sh | shingles_of[ci]) >= near_threshold:
                    dup = True
                    break
            if dup:
                near_removed += 1
                continue
            idx = len(final)
            final.append(d)
            shingles_of.append(sh)
            for bi in range(MH_BANDS):
                key = (bi, tuple(sig[bi * band_rows:(bi + 1) * band_rows]))
                buckets.setdefault(key, []).append(idx)
        kept = final

    stats = {"input_docs": len(docs), "exact_removed": exact_removed,
             "near_removed": near_removed, "unique_docs": len(kept)}
    if exact_removed or near_removed:
        warnings.append(f"dedup removed {exact_removed} exact + "
                        f"{near_removed} near duplicates")
    return kept, stats


# --------------------------------------------------------------------------- #
# Split + mix + stage slicing
# --------------------------------------------------------------------------- #


def subseed(*parts) -> int:
    """Deterministic 32-bit sub-seed (str.__hash__ is salt-randomized)."""
    h = hashlib.sha256(":".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(h[:4], "little")


def stratified_split(docs: list[dict], eval_ratio: float,
                     seed: int) -> tuple[list[dict], list[dict]]:
    """Deterministic per-domain split; eval gets the first round(n*ratio)
    docs of each domain's seeded shuffle."""
    by_domain: dict[str, list[dict]] = {}
    for d in docs:
        by_domain.setdefault(d["domain"], []).append(d)
    train, eval_ = [], []
    for dom in sorted(by_domain):
        pool = list(by_domain[dom])
        random.Random(subseed(seed, "split", dom)).shuffle(pool)
        n_eval = int(round(len(pool) * eval_ratio)) if eval_ratio > 0 else 0
        eval_.extend(pool[:n_eval])
        train.extend(pool[n_eval:])
    return train, eval_


def mix_select(pool: list[dict], budget_tokens: int, mix: dict[str, float],
               seed: int, warnings: list[str]) -> list[dict]:
    """Fill per-domain token quotas from `mix`; renormalize over present
    domains, then redistribute leftover budget round-robin."""
    by_domain: dict[str, list[dict]] = {}
    for d in pool:
        by_domain.setdefault(d["domain"], []).append(d)
    for dom in by_domain:
        random.Random(subseed(seed, "mix", dom)).shuffle(by_domain[dom])

    present = {d: v for d, v in by_domain.items() if v}
    weights = {d: mix.get(d, 0.0) for d in present}
    for d in mix:
        if d not in present and mix[d] > 0:
            warnings.append(f"domain {d!r} requested at mix {mix[d]:.2f} "
                            f"but has no documents; renormalized out")
    total_w = sum(weights.values())
    if total_w <= 0:
        weights = {d: 1.0 for d in present}
        total_w = float(len(present))
    quota = {d: int(budget_tokens * weights[d] / total_w) for d in present}

    selected: dict[str, list[dict]] = {}
    used_ids: set[str] = set()
    for dom in sorted(present):
        acc, taken = 0, []
        for d in by_domain[dom]:
            if acc >= quota[dom]:
                break
            taken.append(d)
            used_ids.add(d["doc_id"])
            acc += d["approx_tokens"]
        if acc < quota[dom]:
            warnings.append(
                f"domain {dom!r}: only {acc} approx tokens available for "
                f"quota {quota[dom]} (shortfall {quota[dom] - acc})")
        selected[dom] = taken

    # redistribute leftover budget over remaining docs, largest deficits first
    remaining = {d: [x for x in by_domain[d] if x["doc_id"] not in used_ids]
                 for d in present}
    cur = sum(d["approx_tokens"] for ds in selected.values() for d in ds)
    order = sorted(present, key=lambda d: -weights[d])
    progressed = True
    while cur < budget_tokens and progressed:
        progressed = False
        for dom in order:
            if cur >= budget_tokens:
                break
            if remaining[dom]:
                d = remaining[dom].pop(0)
                selected[dom].append(d)
                cur += d["approx_tokens"]
                progressed = True

    merged = [d for dom in sorted(selected) for d in selected[dom]]
    random.Random(subseed(seed, "order")).shuffle(merged)
    return merged


def stage_slices(docs: list[dict], stages: list[str],
                 scale: float = 1.0) -> dict[str, list[dict]]:
    """Cumulative prefix slices: each stage gets docs[:pos] up to its token
    budget (stages must be sorted by ascending budget)."""
    out: dict[str, list[dict]] = {}
    acc = 0
    pos = 0
    for st in stages:
        budget = int(STAGE_TOKENS[st] * scale)
        while pos < len(docs) and acc < budget:
            acc += docs[pos]["approx_tokens"]
            pos += 1
        out[st] = docs[:pos]
    return out


def domain_report(docs: list[dict]) -> dict:
    by: dict[str, dict] = {}
    total_chars = sum(d["n_chars"] for d in docs)
    for d in docs:
        e = by.setdefault(d["domain"], {"docs": 0, "chars": 0, "approx_tokens": 0})
        e["docs"] += 1
        e["chars"] += d["n_chars"]
        e["approx_tokens"] += d["approx_tokens"]
    for e in by.values():
        e["ratio"] = round(e["chars"] / total_chars, 4) if total_chars else 0.0
    return by


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #


def prep(args) -> dict:
    warnings: list[str] = []
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    docs: list[dict] = []
    for spec in args.src:
        path_s, _, dom = spec.partition("=")
        if dom and dom not in DOMAINS:
            raise SystemExit(f"unknown domain {dom!r} in --src {spec!r} "
                             f"(valid: {', '.join(DOMAINS)})")
        src = Path(path_s)
        if not src.exists():
            raise SystemExit(f"--src path does not exist: {src}")
        docs.extend(read_documents(src, dom or None, args.doc_chars, warnings))
    if not docs:
        raise SystemExit("no documents ingested from --src")

    for d in docs:
        d["n_chars"] = len(d["text"])
        d["approx_tokens"] = approx_tokens(d["text"])

    docs, dedup_stats = dedup(
        docs, None if args.no_near_dedup else args.near_dup_threshold, warnings)

    mix = dict(DEFAULT_MIX)
    if args.mix:
        for part in args.mix.split(","):
            k, _, v = part.partition("=")
            if k not in DOMAINS:
                raise SystemExit(f"unknown domain {k!r} in --mix")
            mix[k] = float(v)
    if sum(mix.values()) <= 0:
        raise SystemExit("--mix sums to zero")

    train_pool, eval_pool = stratified_split(docs, args.eval_ratio, args.seed)
    stages = sorted(set(args.stages.split(",")),
                    key=lambda st: STAGE_TOKENS.get(st, 0))
    for st in stages:
        if st not in STAGE_TOKENS:
            raise SystemExit(f"unknown stage {st!r} (valid: {', '.join(STAGE_TOKENS)})")
    max_budget = max(STAGE_TOKENS[st] for st in stages)

    train_sel = mix_select(train_pool, max_budget, mix, args.seed, warnings)
    eval_sel = mix_select(eval_pool, int(max_budget * args.eval_ratio),
                          mix, args.seed + 1, warnings)
    train_stages = stage_slices(train_sel, stages)
    eval_stages = stage_slices(eval_sel, stages, scale=args.eval_ratio)

    stats = {"seed": args.seed, "eval_ratio": args.eval_ratio,
             "mix_requested": mix, "dedup": dedup_stats,
             "pools": {"train": domain_report(train_pool),
                       "eval": domain_report(eval_pool)},
             "stages": {}, "warnings": warnings}
    for st in stages:
        for split, sel in (("train", train_stages[st]), ("eval", eval_stages[st])):
            path = out_dir / f"corpus_{split}_{st}.jsonl"
            with open(path, "w", encoding="utf-8") as f:
                for d in sel:
                    f.write(json.dumps(
                        {"doc_id": d["doc_id"], "domain": d["domain"],
                         "src": d["src"], "n_chars": d["n_chars"],
                         "approx_tokens": d["approx_tokens"],
                         "text": d["text"]},
                        ensure_ascii=False) + "\n")
            stats["stages"].setdefault(st, {})[split] = {
                "docs": len(sel),
                "chars": sum(d["n_chars"] for d in sel),
                "approx_tokens": sum(d["approx_tokens"] for d in sel),
                "by_domain": domain_report(sel),
                "path": path.name}
    (out_dir / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n")

    for w in warnings:
        print(f"[warn] {w}", file=sys.stderr)
    for st in stages:
        tr = stats["stages"][st]["train"]
        ev = stats["stages"][st]["eval"]
        print(f"[{st}] train {tr['docs']} docs / {tr['approx_tokens']} approx-tok "
              f"(budget {STAGE_TOKENS[st]}), eval {ev['docs']} docs / "
              f"{ev['approx_tokens']} approx-tok")
    print(f"dedup: {dedup_stats['input_docs']} -> {dedup_stats['unique_docs']} "
          f"unique ({dedup_stats['exact_removed']} exact, "
          f"{dedup_stats['near_removed']} near removed)")
    print(f"stats -> {out_dir / 'stats.json'}")
    return stats


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", action="append", required=True,
                   help="PATH or PATH=DOMAIN (repeatable); dirs are scanned "
                        "recursively for text/code/JSONL files")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--mix", default=None,
                   help="comma list, e.g. code=0.4,agent=0.25,tech_docs=0.15,"
                        "japanese=0.1,general_math=0.1")
    p.add_argument("--eval-ratio", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stages", default="s0,s1,s2",
                   help="comma subset of s0,s1,s2")
    p.add_argument("--doc-chars", type=int, default=4096,
                   help="max characters per document chunk")
    p.add_argument("--near-dup-threshold", type=float, default=0.7,
                   help="5-gram shingle Jaccard threshold for near-dedup")
    p.add_argument("--no-near-dedup", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    prep(parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
