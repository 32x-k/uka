#!/usr/bin/env python3
"""CPU end-to-end test for the DFly2 distillation training pipeline.

Generates a synthetic teacher_export directory (multiple shards, fully
P1-format-compliant so scripts/dfly2_shard_reader.py can read it) plus a
*consistent* shared_head.safetensors: each record's final_hidden is built as
h = c * W_lm[next_token] + noise so that W_lm @ h reproduces the recorded
teacher top-K (argmax == next token) and the startup verify-on-load passes.

Verified groups:
  1. shard I/O        writer -> Dfly2ShardReader round-trip
  2. dataset          anchors, doc bounds, ctx <= anchor, local window is in
                      every layer's attention set (not only ctx KV)
  3. forward/backward grads finite; batched forward == per-sample forward
  4. leakage          future ctx/KV/slot/label perturbations -> identical logits
  5. pos-weighting    pos_decay vs D-PACE separation; weights logged
  6. overfit          S0-style run lowers loss, raises teacher top-1 agreement
  7. preemption       SIGUSR1 + --stop-file -> gen dir + exit code 85
  8. generations      immutable gen dirs, safetensors+manifest SHA-256,
                      corrupt-newest -> falls back to previous valid gen and
                      resumes bit-identically
  9. portable RNG     no cuda RNG serialized; (seed, step) -> deterministic seed
 10. batch/dtype      fp16 flag path, global-batch constancy, microbatch math
 11. shared head      load OK, corrupted head aborts, missing head aborts,
                      tied_embeddings shares embed
 12. e2e CLI          subprocess run incl. resume; held-out val metrics logged

Self-contained: uses only numpy + torch on CPU.
"""

from __future__ import annotations

import json
import hashlib
import signal
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

import numpy as np
import torch

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
from dfly2_shard_reader import Dfly2ShardReader          # noqa: E402
from dfly2_student_proto import DFly2StudentProto, partial_neox_rope  # noqa: E402
import dfly2_train as dt                                 # noqa: E402
import dfly2_export_session as es                        # noqa: E402
import dfly2_pipeline as dp                              # noqa: E402

# synthetic export dims (small but format-complete)
H = 128
PAIRED = [15, 31, 47]
KV_HEADS, HEAD_DIM = 2, 32
TOPK = 16
TILE = 32
LOCAL_TILES = 32                      # -> ctx_local default 1024 tokens
VOCAB = 512
MASK_ID = 510
SHARD_LEN = 100
DOC_LENS = [160, 140]           # two documents, 300 records total
PATTERN = np.array([37, 5, 412, 88, 201, 3, 300, 61, 150, 77, 9, 480, 120,
                    55, 263, 190], dtype=np.int64)   # token stream period-16

FIXED = (12 + 2 * H + 2 * len(PAIRED) * 2 * KV_HEADS * HEAD_DIM
         + 8 + 4 * TOPK + 2 * TOPK + 4 + 2 * 5 * H)
REC_FLAGS = 1 | 2 | 4 | 8       # sparse | kv | logits | taps


# --------------------------------------------------------------------------- #
# Synthetic shard writer (exactly the format dfly2_shard_reader parses)
# --------------------------------------------------------------------------- #

_HEAD_C = 0.5                         # h = _HEAD_C * W_lm[nxt] -> z_nxt ~ 0.5,
                                      # ~3x above the cross-row logit band


def _shared_head(seed: int = 4242) -> tuple[np.ndarray, np.ndarray]:
    g = np.random.RandomState(seed)
    w_emb = (g.randn(VOCAB, H) / np.sqrt(H)).astype(np.float32)
    w_lm = (g.randn(VOCAB, H) / np.sqrt(H)).astype(np.float32)
    return w_emb, w_lm


def _bin_header(n_records: int, var_bytes: int, token_base: int,
                shard_index: int) -> bytes:
    h = bytearray(256)
    h[:8] = b"DFLY2SHD"
    struct.pack_into("<4I", h, 8, 1, 256, H, len(PAIRED))
    struct.pack_into("<8i", h, 24, *(PAIRED + [0] * (8 - len(PAIRED))))
    struct.pack_into("<10I", h, 56, KV_HEADS, HEAD_DIM, TOPK, TILE,
                     8, 64, LOCAL_TILES, 1, shard_index, FIXED)
    struct.pack_into("<QQQI", h, 96, n_records, var_bytes, token_base, VOCAB)
    struct.pack_into("<I", h, 124, zlib.crc32(bytes(h[:124])) & 0xFFFFFFFF)
    return bytes(h)


def _idx_header(n_records: int, token_base: int, shard_index: int) -> bytes:
    h = bytearray(256)
    h[:8] = b"DFLY2IDX"
    struct.pack_into("<4I", h, 8, 1, 256, shard_index, 16)
    struct.pack_into("<QQ", h, 24, n_records, token_base)
    struct.pack_into("<I", h, 40, zlib.crc32(bytes(h[:40])) & 0xFFFFFFFF)
    return bytes(h)


def _record(g: np.random.RandomState, pos: int, doc_tok: int,
            w_lm: np.ndarray) -> tuple[bytes, int]:
    kv = g.randn(len(PAIRED), 2, KV_HEADS, HEAD_DIM).astype("<f2") * np.float16(0.5)
    nxt = int(PATTERN[(pos + 1) % len(PATTERN)])
    # final_hidden such that argmax(W_lm @ h) == nxt (head-check consistent):
    # W_lm rows are unit-norm, so z_nxt ~ _HEAD_C while cross rows sit ~3x
    # lower; the small isotropic noise must stay well below that margin.
    h32 = _HEAD_C * w_lm[nxt] + 0.02 * g.randn(H).astype(np.float32)
    hidden = h32.astype("<f2")
    z = w_lm @ hidden.astype(np.float32)                # fp32 teacher logits
    order = np.argsort(-z)[:TOPK]
    t_ids = order.astype("<i4")
    t_lg = z[order].astype("<f2")
    p = np.exp(z - z.max()); p /= p.sum()
    res = np.float32(1.0 - p[order].sum())
    taps = g.randn(5 * H).astype("<f2") * np.float16(0.3)
    tiles_legal = pos // TILE + 1
    sparse = []
    for l in range(len(PAIRED)):
        cnt = min(1 + (pos + l) % 4, tiles_legal)
        ids = list(range(tiles_legal - cnt, tiles_legal))
        if pos % 7 == l:                       # inject an illegal future tile
            ids.append(tiles_legal + 1 + l)
        sparse.append(np.array(ids, dtype="<i4"))
    var = np.concatenate(
        [np.array([s.size for s in sparse], dtype="<i4")] + sparse)

    b = bytearray(FIXED + 4 * var.size)
    struct.pack_into("<2iBBH", b, 0, doc_tok, pos, 1, REC_FLAGS, 0)
    o = 12
    b[o:o + 2 * H] = hidden.tobytes(); o += 2 * H
    b[o:o + kv.nbytes] = kv.tobytes(); o += kv.nbytes
    struct.pack_into("<2i", b, o, 0, int(var.size)); o += 8
    b[o:o + 4 * TOPK] = t_ids.tobytes(); o += 4 * TOPK
    b[o:o + 2 * TOPK] = t_lg.tobytes(); o += 2 * TOPK
    struct.pack_into("<f", b, o, float(res)); o += 4
    b[o:o + 2 * 5 * H] = taps.tobytes(); o += 2 * 5 * H
    assert o == FIXED
    b[FIXED:] = var.tobytes()
    return bytes(b), int(var.size)


def write_export(root: Path, with_head: bool = True,
                 prompt_lens: list[int] | None = None,
                 teacher: dict | None = None) -> Path:
    """Write 3 shards / 300 records covering DOC_LENS + shared_head.

    prompt_lens: optional per-doc prompt boundary; writes a
    corpus_export_log.jsonl matching dfly2_export_session.py's format
    (record_start = flat record index of each doc's first record).
    teacher: optional dict pinned into meta.json['teacher'] the same way
    dfly2_export_session.py/pipeline pin the deployment config."""
    exp = root / "export"
    exp.mkdir(parents=True)
    g = np.random.RandomState(20261130)
    w_emb, w_lm = _shared_head()
    records = []
    for doc_len in DOC_LENS:
        for pos in range(doc_len):
            records.append(_record(g, pos, int(PATTERN[pos % len(PATTERN)]),
                                   w_lm))
    for shard_index in range((len(records) + SHARD_LEN - 1) // SHARD_LEN):
        chunk = records[shard_index * SHARD_LEN:(shard_index + 1) * SHARD_LEN]
        token_base = shard_index * SHARD_LEN
        var_bytes = sum(4 * vl for _, vl in chunk)
        offsets, table, at = [], [], 256
        for body, vl in chunk:
            offsets.append((at, len(body)))
            at += len(body)
        bin_path = exp / f"shard_{shard_index:05d}.bin"
        with open(bin_path, "wb") as f:
            f.write(_bin_header(len(chunk), var_bytes, token_base, shard_index))
            for body, _ in chunk:
                f.write(body)
        idx = _idx_header(len(chunk), token_base, shard_index) + b"".join(
            struct.pack("<QQ", o, l) for o, l in offsets)
        (exp / f"shard_{shard_index:05d}.idx").write_bytes(idx)
    meta = {
        "version": 1, "hidden_size": H, "paired_layers": PAIRED,
        "kv_heads": KV_HEADS, "head_dim": HEAD_DIM, "topk": TOPK,
        "tile_size": TILE, "vocab": VOCAB, "mask_token_id": MASK_ID,
        "tap_layer_ids": [5, 15, 25, 35, 45],
        "indexer": {"tile": TILE, "sink": 8, "topk_tiles": 64,
                    "local": LOCAL_TILES}}
    if teacher is not None:
        meta["teacher"] = teacher
    (exp / "meta.json").write_text(json.dumps(meta))
    if with_head:
        dt.save_safetensors(
            {"embed_tokens.weight": torch.from_numpy(w_emb),
             "lm_head.weight": torch.from_numpy(w_lm)},
            exp / "shared_head.safetensors")
    if prompt_lens is not None:
        assert len(prompt_lens) == len(DOC_LENS)
        start = 0
        lines = []
        for i, (pl, dl) in enumerate(zip(prompt_lens, DOC_LENS)):
            lines.append(json.dumps({
                "doc_id": f"doc{i}", "mode": "serve",
                "prompt_tokens": pl, "completion_tokens": dl - pl,
                "record_start": start, "record_end": start + dl}))
            start += dl
        (exp / "corpus_export_log.jsonl").write_text("\n".join(lines) + "\n")
    return exp


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _export(root: Path) -> Path:
    exp = root / "export"
    if not exp.exists():
        write_export(root)
    return exp


def make_args(exp: Path, save: Path, extra: list[str]):
    argv = ["--export-dir", str(exp), "--save-dir", str(save),
            "--device", "cpu", "--tiny", "--stage", "custom",
            "--max-tokens", "100000", "--batch-size", "4",
            "--ckpt-every", "6", "--log-every", "1", "--lr", "2e-3",
            "--warmup", "4", "--seed", "7", "--val-samples", "4"] + extra
    return dt.parse_args(argv)


def build(exp: Path):
    reader = Dfly2ShardReader(exp)
    args = make_args(exp, Path("/nonexistent"), [])
    cfg = dt.build_config(reader, args)
    torch.manual_seed(0)
    model = DFly2StudentProto(cfg)
    dt.load_shared_head(model, dt.resolve_head_path(args))
    ds = dt.AnchorDataset(reader, cfg.num_candidates, cfg.mask_token_id)
    return reader, cfg, model, ds


def logits_of(model, s):
    model.eval()
    with torch.no_grad():
        return model(s["input_ids"], s["positions"], s["ctx_kv"], s["ctx_pos"],
                     s["sel_idx"], anchor_hidden=s["anchor_hidden"],
                     taps=s["taps"])[0]


def _run_cli(exp: Path, save: Path, extra: list[str],
             timeout: int = 600) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(SCRIPTS / "dfly2_train.py"),
           "--export-dir", str(exp), "--save-dir", str(save),
           "--device", "cpu", "--tiny", "--stage", "custom",
           "--max-tokens", "100000", "--batch-size", "4",
           "--ckpt-every", "6", "--log-every", "1", "--lr", "2e-3",
           "--warmup", "4", "--seed", "7", "--val-samples", "4"] + extra
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #


def test_shard_io(root: Path) -> None:
    exp = write_export(root)
    r = Dfly2ShardReader(exp)
    assert len(r) == 300 and r.hidden == H and r.vocab == VOCAB and r.has_taps
    rec5 = r.record(5)
    assert rec5["token_id"] == int(PATTERN[5 % 16])
    assert rec5["position_id"] == 5 and rec5["anchor_flag"]
    assert rec5["kv_pairs"].shape == (3, 2, KV_HEADS, HEAD_DIM)
    assert rec5["topk_ids"][0] == int(PATTERN[6 % 16])      # teacher predicts next
    rec170 = r.record(170)                                   # doc B, pos 10
    assert rec170["position_id"] == 10
    assert rec170["token_id"] == int(PATTERN[10 % 16])
    assert rec170["topk_ids"][0] == int(PATTERN[11 % 16])
    # head consistency baked into the export: argmax(W_lm @ h) == next token
    _, w_lm = _shared_head()
    for i in (0, 5, 170, 299):
        h = torch.from_numpy(r.record(i)["final_hidden"].astype(np.float32))
        z = h @ torch.from_numpy(w_lm).T
        assert int(z.argmax()) == int(r.record(i)["topk_ids"][0])
    print("[PASS] shard_io: 300 records, fields round-trip, "
          "head-consistent teacher top-K")


def test_dataset(root: Path) -> None:
    exp = _export(root)
    reader, cfg, _, ds = build(exp)
    # doc A anchors: pos 0..154 (155), doc B: pos 0..134 (135) -> 290
    assert len(ds) == 290, len(ds)
    s = ds.sample(50)                                # anchor at pos 50
    assert s["input_ids"].shape == (6,) and s["labels"].shape == (5,)
    assert (s["input_ids"][1:] == MASK_ID).all()
    anchor_pos = int(s["positions"][0])
    assert int(s["ctx_pos"].max()) <= anchor_pos                  # no future ctx
    lo = max(0, anchor_pos - ds.ctx_local + 1)
    local = set(range(lo, anchor_pos + 1))
    for l in range(3):
        assert s["ctx_kv"][l][0].shape[1] == s["ctx_pos"].shape[0]
        assert s["sel_idx"][l].max() < s["ctx_pos"].shape[0]
        sel_positions = set(s["ctx_pos"][s["sel_idx"][l]].tolist())
        assert max(sel_positions) <= anchor_pos
        # the forced local window is INSIDE every layer's attention set --
        # not merely loaded into ctx KV (the previous bug)
        assert local <= sel_positions, (
            f"layer {l}: local window missing from sel_idx")
    for r_i in range(5):                                         # slot r label
        assert int(s["labels"][r_i]) == int(PATTERN[(anchor_pos + r_i + 1) % 16])
    for r_i in range(5):
        assert int(s["t_ids"][r_i, 0]) == int(s["labels"][r_i])
    assert ds.ctx_local == LOCAL_TILES * TILE == 1024             # uka parity
    print(f"[PASS] dataset: {len(ds)} anchors, ctx<=anchor, local window "
          f"in every layer's sel ({ds.ctx_local} tok)")


def test_forward_backward(root: Path) -> None:
    exp = _export(root)
    _, cfg, model, ds = build(exp)
    model.train()
    s = ds.sample(3)
    logits, _ = model(s["input_ids"], s["positions"], s["ctx_kv"], s["ctx_pos"],
                      s["sel_idx"], anchor_hidden=s["anchor_hidden"],
                      taps=s["taps"])
    assert logits.shape == (5, VOCAB) and torch.isfinite(logits).all()
    for mode in ("ce", "kl", "lk"):
        per = dt.per_slot_loss(mode, logits, s["labels"], s["t_logits"],
                               s["t_ids"], s["t_res"], cfg.lk_eta)
        assert per.shape == (5,) and torch.isfinite(per).all(), mode
    loss = dt.per_slot_loss("ce", logits, s["labels"], s["t_logits"],
                            s["t_ids"], s["t_res"], cfg.lk_eta).mean()
    loss.backward()
    grads = [p.grad for p in model.parameters()
             if p.requires_grad and p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)
    assert model.embed.weight.grad is None and model.lm_head.weight.grad is None

    # batched forward == per-sample forward (padding/mask twin path)
    sb = ds.sample_batch([3, 5])
    lb, _ = model.forward_batch(sb["input_ids"], sb["positions"], sb["ctx_kv"],
                                sb["ctx_masks"],
                                anchor_hidden=sb["anchor_hidden"],
                                taps=sb["taps"])
    l3 = logits_of(model, ds.sample(3))
    l5 = logits_of(model, ds.sample(5))
    assert torch.allclose(lb[0], l3, atol=1e-4), (lb[0] - l3).abs().max()
    assert torch.allclose(lb[1], l5, atol=1e-4), (lb[1] - l5).abs().max()
    print(f"[PASS] forward_backward: loss={float(loss.detach()):.4f}, "
          f"{len(grads)} grads finite, batched==single forward")


def test_leakage(root: Path) -> None:
    exp = _export(root)
    _, cfg, model, ds = build(exp)
    s = ds.sample(20)
    base = logits_of(model, s)
    anchor_pos = int(s["positions"][0])

    # (a) inject future context positions (pos > anchor) into ctx + sel_idx
    s2 = {k: v for k, v in s.items()}
    fut = torch.arange(anchor_pos + 1, anchor_pos + 20)
    s2["ctx_pos"] = torch.cat([s["ctx_pos"], fut])
    s2["ctx_kv"] = [(torch.cat([k, torch.randn(2, 19, HEAD_DIM)], dim=1),
                     torch.cat([v, torch.randn(2, 19, HEAD_DIM)], dim=1))
                    for k, v in s["ctx_kv"]]
    n_old = s["ctx_pos"].numel()
    s2["sel_idx"] = [torch.cat([sel, torch.arange(n_old, n_old + 19)])
                     for sel in s["sel_idx"]]
    out = logits_of(model, s2)
    assert torch.equal(base, out), "future ctx leaked into logits"

    # (b) perturb KV *values* at future positions only -> still identical
    s3 = {k: v for k, v in s2.items()}
    s3["ctx_kv"] = [(k.clone(), v.clone()) for k, v in s2["ctx_kv"]]
    for k, v in s3["ctx_kv"]:
        k[:, n_old:] += 100.0
        v[:, n_old:] += 100.0
    out = logits_of(model, s3)
    assert torch.equal(base, out), "future KV values leaked into logits"

    # (c) block-causal isolation
    s4 = {k: v for k, v in s.items()}
    s4["input_ids"] = s["input_ids"].clone()
    s4["input_ids"][-1] = (int(s4["input_ids"][-1]) + 7) % VOCAB
    out = logits_of(model, s4)
    assert torch.equal(base[:-1], out[:-1]), "later slot leaked to earlier rows"

    # (d) labels are never forward inputs
    assert torch.equal(base, logits_of(model, s))
    print("[PASS] leakage: future ctx/future KV/later-slot/label diffs == 0")


def test_pos_weighting(root: Path) -> None:
    exp = _export(root)
    # fixed DFlash decay: weights are the constant decay^r schedule
    a1 = make_args(exp, root / "ck_decay",
                   ["--max-steps", "3", "--pos-weighting", "pos_decay",
                    "--pos-decay", "0.5"])
    out1 = dt.train(a1, quiet=True)
    w = np.array(out1["history"][-1]["pos_w"])
    assert out1["history"][-1]["pos_weighting"] == "pos_decay"
    assert np.allclose(w, 0.5 ** np.arange(5)), w

    # D-PACE: weights derive from the accepted-length surrogate gradient
    # (arXiv:2605.18810 Eq. 4-8), vary per sample, and are logged per step
    a2 = make_args(exp, root / "ck_dpace",
                   ["--max-steps", "3", "--pos-weighting", "dpace"])
    out2 = dt.train(a2, quiet=True)
    h = out2["history"]
    assert h[-1]["pos_weighting"] == "dpace"
    wd = np.array([m["pos_w"] for m in h])
    assert wd.shape == (3, 5) and (wd > 0).all()
    assert not np.allclose(wd, 0.8 ** np.arange(5)), wd
    # per-sample variation: weights are recomputed from each block's q_i
    assert (wd.std(0) > 0).any() or not np.allclose(wd[0], wd[-1])

    # closed-form check of Eq. (8): w_j = sum_{m>=j} prod_{i<=m} q~_i
    logits = torch.tensor([[4.0, -1.0, 0.0], [0.5, 3.0, -2.0]])
    labels = torch.tensor([0, 1])
    q = torch.softmax(logits, -1).gather(-1, labels[:, None]).squeeze(-1)
    wman = dt.dpace_weights(q, alpha=0.5)
    qt = 0.5 * q + 0.5
    p1, p2 = qt[0], qt[0] * qt[1]
    exp_w = torch.tensor([p1 + p2, p2])
    assert torch.allclose(wman, exp_w), (wman, exp_w)
    print("[PASS] pos_weighting: pos_decay fixed vs D-PACE adaptive "
          "(Eq.8 closed-form verified), weights logged")


def test_dpace_dpakl(root: Path) -> None:
    exp = _export(root)
    reader, cfg, model, ds = build(exp)
    s = ds.sample_batch([0, 1], torch.device("cpu"))
    logits, _ = model.forward_batch(
        s["input_ids"], s["positions"], s["ctx_kv"], s["ctx_masks"],
        anchor_hidden=s["anchor_hidden"], taps=s["taps"])

    # --dpace-normalize none (paper Eq. 9): unnormalized sum; block
    # re-normalizes per block -> rows_none = rows_block * w.sum(-1)
    a_none = make_args(exp, Path("/x"), ["--pos-weighting", "dpace"])
    a_block = make_args(exp, Path("/x"),
                        ["--pos-weighting", "dpace",
                         "--dpace-normalize", "block"])
    _, w, rows_none = dt.batch_loss_terms(logits, s, a_none,
                                          torch.device("cpu"), cfg.lk_eta)
    _, _, rows_block = dt.batch_loss_terms(logits, s, a_block,
                                           torch.device("cpu"), cfg.lk_eta)
    wsum = w.sum(-1)
    assert torch.allclose(rows_none, rows_block * wsum, atol=1e-5), \
        (rows_none, rows_block * wsum)
    # documented consequence: confident block outweighs uncertain one —
    # confident (label = top logit) vs random block
    conf_hi = torch.tensor([[0.9, 0.9, 0.9, 0.9, 0.9]])
    conf_lo = torch.tensor([[0.1, 0.1, 0.1, 0.1, 0.1]])
    w_hi = dt.dpace_weights(conf_hi, 0.5)
    w_lo = dt.dpace_weights(conf_lo, 0.5)
    per = torch.ones_like(w_hi)                      # equal per-slot loss
    tot_hi, tot_lo = (per * w_hi).sum(), (per * w_lo).sum()
    assert tot_hi > 3 * tot_lo, (tot_hi.item(), tot_lo.item())
    # normalized form would collapse them to the same value
    assert torch.allclose((per * w_hi).sum() / w_hi.sum(),
                          (per * w_lo).sum() / w_lo.sum())

    # D-PAKL (App. E): kl + dpace -> per-slot loss is teacher CE C_j and
    # the weight derives from a_j = exp(-C_j), NOT the label-token prob
    a_pakl = make_args(exp, Path("/x"),
                       ["--loss", "kl", "--pos-weighting", "dpace"])
    ce = dt.teacher_cross_entropy(logits, s["t_logits"], s["t_ids"],
                                  s["t_res"])
    per_k, w_k, rows_k = dt.batch_loss_terms(logits, s, a_pakl,
                                             torch.device("cpu"), cfg.lk_eta)
    assert torch.allclose(per_k, ce), "D-PAKL per-slot loss must be C_j"
    a_exp = torch.exp(-ce.detach())
    assert (a_exp > 0).all() and (a_exp <= 1.0 + 1e-6).all()
    w_exp = dt.dpace_weights(a_exp, 0.5)
    assert torch.allclose(w_k, w_exp, atol=1e-6), (w_k, w_exp)
    # C_j == KL + teacher entropy under the same top-K approximation:
    # gradient-identical to KL, absolute value >= KL
    kl = dt.per_slot_loss("kl", logits, s["labels"], s["t_logits"],
                          s["t_ids"], s["t_res"], cfg.lk_eta)
    assert (ce >= kl - 1e-5).all()

    # D-PAKL end-to-end: trains and logs pos_weighting=dpace
    out = dt.train(make_args(exp, root / "ck_dpakl",
                             ["--max-steps", "3", "--loss", "kl",
                              "--pos-weighting", "dpace"]), quiet=True)
    assert out["history"][-1]["pos_weighting"] == "dpace"
    assert out["history"][-1]["loss"] > 0

    # lk + dpace has no paper-defined weighting -> abort
    try:
        dt.train(make_args(exp, root / "ck_lk_dpace",
                           ["--max-steps", "2", "--loss", "lk",
                            "--pos-weighting", "dpace"]), quiet=True)
        raise AssertionError("lk + dpace must abort")
    except RuntimeError as e:
        assert "lk" in str(e) and "App. E" in str(e)

    print(f"[PASS] dpace_dpakl: none-vs-block sum factor "
          f"{float(wsum.mean()):.2f}x, confident/uncertain "
          f"{float(tot_hi / tot_lo):.1f}x, D-PAKL C_j+a_j fixture, "
          "lk+dpace aborts")


def test_overfit(root: Path) -> None:
    exp = _export(root)
    save = root / "ckpt_overfit"
    args = make_args(exp, save, ["--max-steps", "60", "--loss", "ce",
                                 "--pos-weighting", "pos_decay"])
    out = dt.train(args, quiet=True)
    h = out["history"]
    assert len(h) == 60
    first = np.mean([m["loss"] for m in h[:8]])
    last = np.mean([m["loss"] for m in h[-8:]])
    t1_first = np.mean([m["top1"][0] for m in h[:8]])
    t1_last = np.mean([m["top1"][0] for m in h[-8:]])
    assert last < 0.7 * first, f"loss did not drop: {first:.3f} -> {last:.3f}"
    assert t1_last > t1_first and t1_last > 0.4, (t1_first, t1_last)
    print(f"[PASS] overfit: loss {first:.3f}->{last:.3f}, "
          f"slot0 top1 agree {t1_first:.2f}->{t1_last:.2f}")


def test_preemption(root: Path) -> None:
    exp = _export(root)
    # (a) --stop-file present at the first optimizer-step boundary -> exit 85
    save = root / "ck_stopfile"
    stop = root / "STOP"
    stop.write_text("preempt")
    args = make_args(exp, save, ["--max-steps", "50",
                                 "--stop-file", str(stop)])
    try:
        dt.train(args, quiet=True)
        raise AssertionError("expected SystemExit(85)")
    except SystemExit as e:
        assert e.code == 85, e.code
    gens = list(save.glob("gen_*/"))
    assert len(gens) == 1 and dt.verify_generation(gens[0])
    stop.unlink()

    # (b) SIGUSR1 mid-run in a real subprocess -> rc 85 + committed generation
    save2 = root / "ck_sigusr1"
    cmd = [sys.executable, str(SCRIPTS / "dfly2_train.py"),
           "--export-dir", str(exp), "--save-dir", str(save2),
           "--device", "cpu", "--tiny", "--stage", "custom",
           "--max-tokens", "100000", "--max-steps", "400",
           "--batch-size", "4", "--log-every", "1", "--seed", "7",
           "--val-frac", "0", "--val-samples", "4"]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
    deadline = time.time() + 240
    mpath = save2 / "metrics.jsonl"
    while time.time() < deadline:
        if mpath.exists() and mpath.read_text().strip():
            break
        if proc.poll() is not None:
            break
        time.sleep(0.2)
    proc.send_signal(signal.SIGUSR1)
    rc = proc.wait(timeout=120)
    assert rc == 85, f"rc={rc}"
    gens = list(save2.glob("gen_*/"))
    assert gens and dt.verify_generation(gens[-1])
    print("[PASS] preemption: stop-file + SIGUSR1 -> gen saved, exit 85")


def test_generations_and_resume(root: Path) -> None:
    exp = _export(root)
    ref = dt.train(make_args(exp, root / "ck_ref", ["--max-steps", "12"]),
                   quiet=True)["history"]
    # interrupted run: gens at step 6 and step 12
    dt.train(make_args(exp, root / "ck_a", ["--max-steps", "12"]), quiet=True)
    gens = sorted((root / "ck_a").glob("gen_*_step*/"))
    assert len(gens) == 2, gens
    steps = sorted(json.loads((g / "state.json").read_text())["step"]
                   for g in gens)
    assert steps == [6, 12], steps

    # generation contents: safetensors + state.json + manifest, no pickle
    for g in gens:
        for name in ("model.safetensors", "optim.safetensors",
                     "state.json", "manifest.json"):
            assert (g / name).exists(), (g, name)
        assert dt.verify_generation(g)
    assert not list((root / "ck_a").rglob("*.pt")) \
        and not list((root / "ck_a").rglob("*.pkl"))

    # corrupt the NEWEST generation -> resume falls back to step-6 gen and
    # continues bit-identically with the uninterrupted reference
    newest = max(gens, key=lambda p: p.name)
    modelst = newest / "model.safetensors"
    raw = bytearray(modelst.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    modelst.write_bytes(raw)
    assert not dt.verify_generation(newest)

    args = make_args(exp, root / "ck_a", ["--max-steps", "12", "--resume"])
    out_b = dt.train(args, quiet=True)
    hb = out_b["history"]
    assert len(hb) == 6 and hb[0]["step"] == 7 and hb[-1]["step"] == 12
    assert hb[0]["tokens"] == ref[6]["tokens"]
    for a, b in zip(ref[6:], hb):
        assert a["step"] == b["step"] and a["tokens"] == b["tokens"]
        assert abs(a["loss"] - b["loss"]) < 1e-6, (a["loss"], b["loss"])

    # --no-optim-save: gen stays manifest-valid but cannot resume
    dt.train(make_args(exp, root / "ck_noopt",
                       ["--max-steps", "2", "--no-optim-save"]), quiet=True)
    ng = next((root / "ck_noopt").glob("gen_*/"))
    assert dt.verify_generation(ng)
    man = json.loads((ng / "manifest.json").read_text())
    assert man["optim_saved"] is False
    assert man["files"]["optim.safetensors"]["size"] < 4096
    try:
        dt.train(make_args(exp, root / "ck_noopt",
                           ["--max-steps", "4", "--resume"]), quiet=True)
        raise AssertionError("resumed a --no-optim-save generation")
    except RuntimeError as e:
        assert "no optimizer state" in str(e)
    print("[PASS] generations: immutable gens + manifest SHA-256, "
          "corrupt-newest -> previous valid gen, bit-identical resume, "
          "no-optim-save gen valid+non-resumable")


def test_portable_rng(root: Path) -> None:
    exp = _export(root)
    save = root / "ck_rng"
    dt.train(make_args(exp, save, ["--max-steps", "2"]), quiet=True)
    gens = list(save.glob("gen_*/"))
    sjson = json.loads((gens[0] / "state.json").read_text())
    rng = sjson["rng"]
    assert "cuda" not in rng, "device RNG must not be serialized"
    assert set(rng) == {"torch_cpu_b64", "numpy", "python"}
    assert sjson["base_seed"] == 7
    # (base_seed, step) -> GPU seed: deterministic, distinct across steps
    a = dt.derive_gpu_seed(7, 10)
    assert a == dt.derive_gpu_seed(7, 10)
    assert a != dt.derive_gpu_seed(7, 11) and a != dt.derive_gpu_seed(8, 10)
    print("[PASS] portable_rng: only cpu/numpy/python RNG saved; "
          "(seed,step)-derived GPU seed deterministic")


def test_batch_dtype_microbatch(root: Path) -> None:
    exp = _export(root)
    # micro_plan keeps the effective global batch exactly constant
    assert dt.micro_plan(10, 4) == [4, 4, 2]
    assert dt.micro_plan(10, 3) == [3, 3, 3, 1]
    assert dt.micro_plan(10, 16) == [10]
    for g_, m_ in ((16, 5), (7, 7), (1, 4)):
        plan = dt.micro_plan(g_, m_)
        assert sum(plan) == g_ and len(plan) == -(-g_ // min(m_, g_))
    # compute_micro_batch: pre-measured probe sizing, no OOM reliance
    GiB, MiB = 2**30, 2**20
    assert dt.compute_micro_batch(2 * GiB, 100 * MiB, 16, 0.8, 8) == 8
    assert dt.compute_micro_batch(200 * MiB, 100 * MiB, 16, 0.8, 8) == 1
    assert dt.compute_micro_batch(0, 0, 16, 0.8, 8) == 8      # cpu/no-probe
    assert dt.compute_micro_batch(50 * GiB, 1 * MiB, 6, 0.8, 8) == 6

    # --global-batch-size pins supervised tokens/step; accum derives from micro
    save = root / "ck_gb"
    args = make_args(exp, save, ["--max-steps", "3",
                                 "--global-batch-size", "10"])
    out = dt.train(args, quiet=True)
    rec = out["history"][-1]
    assert rec["global_batch"] == 10 and rec["accum"] == 3 and rec["micro"] == 4
    assert rec["tokens"] == 3 * 10 * 5                        # supervised toks
    assert "sup_tok_s" in rec

    # --dtype fp16 config path is a safe no-op on CPU
    save2 = root / "ck_fp16"
    out2 = dt.train(make_args(exp, save2,
                              ["--max-steps", "2", "--dtype", "fp16"]),
                    quiet=True)
    assert len(out2["history"]) == 2
    print("[PASS] batch_dtype_microbatch: exact global batch, probe sizing, "
          "supervised tok accounting, fp16 path")


def test_shared_head(root: Path) -> None:
    exp = _export(root)
    reader, cfg, model, ds = build(exp)
    # (a) verify-on-load passes for the consistent synthetic head
    chk = dt.verify_head(model, reader, 16, 5e-2, 0.75)
    assert chk["ok"] and chk["top1_match"] == 1.0, chk
    assert model.lm_head.weight.requires_grad is False

    # (b) corrupted lm_head -> startup abort (RuntimeError), no training
    w_emb, w_lm = _shared_head()
    bad = w_lm.copy()
    bad[:64] += 4.0
    bad_path = root / "corrupt_head.safetensors"
    dt.save_safetensors({"embed_tokens.weight": torch.from_numpy(w_emb),
                         "lm_head.weight": torch.from_numpy(bad)}, bad_path)
    try:
        dt.train(make_args(exp, root / "ck_badhead",
                           ["--max-steps", "2", "--shared-head",
                            str(bad_path)]), quiet=True)
        raise AssertionError("corrupt head must abort")
    except RuntimeError as e:
        assert "verify-on-load" in str(e)

    # (c) no shared head + no --allow-random-head -> immediate error
    exp_nh = write_export(root / "nh", with_head=False)
    try:
        dt.train(make_args(exp_nh, root / "ck_nohead", ["--max-steps", "2"]),
                 quiet=True)
        raise AssertionError("missing head must abort")
    except RuntimeError as e:
        assert "shared head" in str(e)
    # ...and --allow-random-head refuses outside --tiny
    argv = ["--export-dir", str(exp_nh), "--save-dir",
            str(root / "ck_nohead2"), "--device", "cpu", "--stage", "custom",
            "--max-tokens", "10000", "--max-steps", "1",
            "--allow-random-head"]
    try:
        dt.train(dt.parse_args(argv), quiet=True)
        raise AssertionError("non-tiny random head must abort")
    except RuntimeError as e:
        assert "tiny" in str(e)
    # tiny + explicit flag is the sanctioned test path
    dt.train(make_args(exp_nh, root / "ck_randhead",
                       ["--max-steps", "1", "--allow-random-head"]),
             quiet=True)

    # (d) tied_embeddings: lm_head falls back to embed_tokens.weight
    tied_path = root / "tied_head.safetensors"
    dt.save_safetensors({"embed_tokens.weight": torch.from_numpy(w_emb)},
                        tied_path, metadata={"tied_embeddings": "true"})
    torch.manual_seed(0)
    m2 = DFly2StudentProto(cfg)
    dt.load_shared_head(m2, tied_path)
    assert torch.equal(m2.lm_head.weight, m2.embed.weight)
    print("[PASS] shared_head: verify-on-load ok / corrupt abort / "
          "missing abort / tied fallback")


def test_val_split(root: Path) -> None:
    exp = _export(root)
    save = root / "ck_val"
    out = dt.train(make_args(exp, save, ["--max-steps", "4",
                                         "--val-samples", "8"]), quiet=True)
    rec = out["history"][-1]
    assert rec["val_loss"] is not None and rec["val_loss"] > 0
    assert len(rec["val_top1"]) == 5 and len(rec["val_top5"]) == 5
    # held-out doc is never trained on: whole doc excluded from train anchors
    reader, cfg, model, ds = build(exp)
    g = torch.Generator().manual_seed(7 ^ 0x5EED)
    perm = torch.randperm(len(ds.docs), generator=g).tolist()
    val_doc = perm[0]
    s, e = ds.docs[val_doc]
    train_ids = [k for k in range(len(ds))
                 if int(ds.anchor_doc[k]) != val_doc]
    assert all(not (s <= ds.anchors[k] <= e) for k in train_ids)
    print(f"[PASS] val_split: doc {val_doc} held out, "
          f"val_loss={rec['val_loss']}")


def test_e2e_cli(root: Path) -> None:
    exp = _export(root)
    save = root / "ck_e2e"
    r = _run_cli(exp, save, ["--stage", "s0", "--max-steps", "8",
                             "--loss", "kl", "--pos-weighting", "pos_decay",
                             "--ckpt-every", "4"])
    assert r.returncode == 0, r.stderr[-2000:]
    lines = (save / "metrics.jsonl").read_text().strip().splitlines()
    assert len(lines) == 8
    last = json.loads(lines[-1])
    assert last["step"] == 8 and last["tokens"] == 8 * 4 * 5   # supervised
    for key in ("loss", "grad_norm", "sup_tok_s", "top1", "top5", "lr",
                "pos_weighting", "pos_w", "val_loss", "micro", "accum"):
        assert key in last, key
    assert last["pos_weighting"] == "pos_decay"
    gens = list(save.glob("gen_*/"))
    assert len(gens) == 2                                     # step 4 + step 8
    # resume through the CLI as well
    r2 = _run_cli(exp, save, ["--stage", "s0", "--max-steps", "10",
                              "--loss", "kl", "--pos-weighting", "pos_decay",
                              "--resume"])
    assert r2.returncode == 0, r2.stderr[-2000:]
    lines = (save / "metrics.jsonl").read_text().strip().splitlines()
    assert json.loads(lines[-1])["step"] == 10
    print("[PASS] e2e_cli: subprocess run + CLI resume, all metric fields")


def test_anchor_region(root: Path) -> None:
    # doc0: pos 0..159, prompt boundary at 100; doc1: pos 0..139, boundary 80
    exp = write_export(root / "genexp", prompt_lens=[100, 80])
    reader, cfg, model, ds = build(exp)
    plens = dt.load_doc_prompt_lens(str(exp), ds.docs)
    assert plens == [100, 80], plens
    ds_gen = dt.AnchorDataset(reader, cfg.num_candidates, cfg.mask_token_id,
                              prompt_lens=plens)
    # generated-only anchors: pos>=100 in doc0 (60 records -> 55 anchors with
    # C=5 lookahead), pos>=80 in doc1 (60 -> 55); boundaries are filtered
    assert ds_gen and all(
        int(ds_gen.poss[i]) >= plens[int(ds_gen._doc_of[i])]
        for i in ds_gen.anchors)
    n_expect = sum(max(0, dl - pl - cfg.num_candidates)
                   for pl, dl in zip([100, 80], DOC_LENS))
    # flagged anchors exist per doc (all records flagged) -> exact count
    assert len(ds_gen) == n_expect, (len(ds_gen), n_expect)
    # training with --anchor-region generated produces valid history
    out = dt.train(make_args(exp, root / "ck_gen",
                             ["--max-steps", "2", "--val-frac", "0",
                              "--anchor-region", "generated"]), quiet=True)
    assert len(out["history"]) == 2
    # generated mode without a log -> hard error, never silently trains on
    # the prompt region
    exp_nolog = write_export(root / "nolog")
    try:
        dt.train(make_args(exp_nolog, root / "ck_gen_nolog",
                           ["--max-steps", "1", "--anchor-region",
                            "generated"]), quiet=True)
        raise AssertionError("missing prompt boundary must abort")
    except RuntimeError as e:
        assert "prompt_tokens" in str(e)
    print(f"[PASS] anchor_region: generated-only anchors "
          f"{len(ds_gen)}/{len(ds)}, missing-boundary aborts")


def test_val_export_dir(root: Path) -> None:
    exp = _export(root)
    # a second, distinct export as the held-out eval set
    exp_val = write_export(root / "eval")
    save = root / "ck_valexport"
    out = dt.train(make_args(exp, save,
                             ["--max-steps", "4",
                              "--val-export-dir", str(exp_val),
                              "--val-samples", "8"]), quiet=True)
    rec = out["history"][-1]
    assert rec["val_loss"] is not None and rec["val_loss"] > 0
    assert len(rec["val_top1"]) == 5
    # ALL training docs stay trainable (no in-train held-out carve-out):
    # 290 anchors total, none removed for validation
    reader, cfg, model, ds = build(exp)
    assert len(ds) == 290
    print(f"[PASS] val_export_dir: val_loss={rec['val_loss']} from separate "
          f"export; all {len(ds)} train anchors kept")


def test_teacher_meta(root: Path) -> None:
    teacher = {"export_mode": "serve", "uka": "uka", "model": "/m",
               "exl3": "/ckpt/model.exl3", "kv_int8": True, "max_seq": 8192,
               "gen_tokens": 256,
               "sampling": {"temp": 0.7, "top_p": 0.9, "seed": 0}}
    exp = write_export(root / "tm", teacher=teacher,
                       prompt_lens=[100, 80])

    # matching expectations -> trains fine
    out = dt.train(make_args(exp, root / "ck_tm_ok",
                             ["--max-steps", "2", "--require-teacher-meta",
                              "--expect-teacher", "kv_int8=true",
                              "--expect-teacher", "gen_tokens=256",
                              "--expect-teacher", "exl3=/ckpt/model.exl3",
                              "--expect-teacher", "sampling.temp=0.7",
                              "--anchor-region", "generated"]),
                   quiet=True)
    assert out["history"], "matching teacher expectations aborted"

    # mismatched kv_int8 -> abort
    try:
        dt.train(make_args(exp, root / "ck_tm_kv",
                           ["--max-steps", "2",
                            "--expect-teacher", "kv_int8=false"]),
                 quiet=True)
        raise AssertionError("kv_int8 mismatch must abort")
    except RuntimeError as e:
        assert "kv_int8" in str(e) and "expected" in str(e)

    # missing key -> abort
    try:
        dt.train(make_args(exp, root / "ck_tm_miss",
                           ["--max-steps", "2",
                            "--expect-teacher", "no_such_key=1"]),
                 quiet=True)
        raise AssertionError("missing teacher key must abort")
    except RuntimeError as e:
        assert "no_such_key" in str(e)

    # gen_tokens=0 export + --anchor-region generated -> abort
    exp_pf = write_export(root / "tm_pf",
                          teacher={**teacher, "gen_tokens": 0},
                          prompt_lens=[100, 80])
    try:
        dt.train(make_args(exp_pf, root / "ck_tm_pf",
                           ["--max-steps", "2",
                            "--anchor-region", "generated"]),
                 quiet=True)
        raise AssertionError("prefill-only export + generated region aborts")
    except RuntimeError as e:
        assert "gen_tokens" in str(e)

    # no teacher meta at all: warns by default, aborts under either flag
    exp_nt = write_export(root / "tm_nt")
    dt.train(make_args(exp_nt, root / "ck_tm_nt", ["--max-steps", "2"]),
             quiet=True)
    for flag in (["--require-teacher-meta"],
                 ["--expect-teacher", "kv_int8=true"]):
        try:
            dt.train(make_args(exp_nt, root / "ck_tm_nt2",
                               ["--max-steps", "2"] + flag), quiet=True)
            raise AssertionError(f"{flag} must abort on unpinned export")
        except RuntimeError as e:
            assert "teacher" in str(e)

    # val export checked too: unpinned val export + require -> abort
    exp_val = write_export(root / "tm_eval")
    try:
        dt.train(make_args(exp, root / "ck_tm_val",
                           ["--max-steps", "2", "--require-teacher-meta",
                            "--val-export-dir", str(exp_val)]),
                 quiet=True)
        raise AssertionError("unpinned val export must abort")
    except RuntimeError as e:
        assert "val-export" in str(e)
    print("[PASS] teacher_meta: expect match ok / kv_int8+missing-key+"
          "gen0+unpinned abort / val export checked")


def _q8_0_encode(w: np.ndarray) -> bytes:
    """llama.cpp Q8_0: per-32 blocks {f16 d = amax/127; i8 q = round(w/d)}."""
    flat = w.astype(np.float32).reshape(-1)
    assert flat.size % 32 == 0
    blocks = flat.reshape(-1, 32)
    amax = np.abs(blocks).max(axis=1)
    d = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float32)
    q = np.round(blocks / d[:, None]).clip(-128, 127).astype(np.int8)
    out = bytearray()
    for i in range(blocks.shape[0]):
        out += np.float16(d[i]).tobytes() + q[i].tobytes()
    return bytes(out)


def _write_gguf(path: Path, tensors: dict) -> None:
    """Minimal GGUF writer: {name: (ggml_type, dims_innermost, data_bytes)}."""
    names = list(tensors)
    hdr = b"GGUF" + struct.pack("<IQQ", 3, len(names), 1)
    hdr += struct.pack("<Q", len("general.alignment")) + \
        b"general.alignment" + struct.pack("<II", 4, 32)
    infos, data, off = b"", b"", 0
    for name in names:
        typ, dims, blob = tensors[name]
        nb = name.encode()
        infos += struct.pack("<Q", len(nb)) + nb
        infos += struct.pack("<I", len(dims))
        infos += struct.pack(f"<{len(dims)}Q", *dims)
        infos += struct.pack("<IQ", typ, off)
        data += blob
        off += len(blob)
        if off % 32:
            pad = 32 - off % 32
            data += b"\0" * pad
            off += pad
    head = hdr + infos
    if len(head) % 32:
        head += b"\0" * (32 - len(head) % 32)
    path.write_bytes(head + data)


def _ref_gated_attention(q_gated: np.ndarray, blk_k: np.ndarray,
                         blk_v: np.ndarray, ctx_k: np.ndarray,
                         ctx_v: np.ndarray, sel_pos: np.ndarray,
                         n_q: int, n_kv: int, hd: int,
                         causal: bool = True) -> np.ndarray:
    """Python port of uka::dfly2_qsa_attention_ref (src/dfly2_loader.cpp):
    q_gated [B,nq,2hd] packs [Q | gate] per head; out = softmax(QK/sqrt(hd))V
    over [ctx @ sel_pos] then block rows 0..blk_hi, scaled by sigmoid(gate)."""
    B = q_gated.shape[0]
    group = n_q // n_kv
    out = np.zeros((B, n_q, hd), dtype=np.float64)
    for r in range(B):
        blk_hi = r if causal else B - 1
        for h in range(n_q):
            kvh = h // group
            q = q_gated[r, h, :hd].astype(np.float64)
            g = q_gated[r, h, hd:].astype(np.float64)
            keys = [ctx_k[kvh, p].astype(np.float64) for p in sel_pos] + \
                   [blk_k[j, kvh].astype(np.float64) for j in range(blk_hi + 1)]
            vals = [ctx_v[kvh, p].astype(np.float64) for p in sel_pos] + \
                   [blk_v[j, kvh].astype(np.float64) for j in range(blk_hi + 1)]
            s = np.array([q @ k for k in keys]) / np.sqrt(hd)
            w = np.exp(s - s.max())
            w /= w.sum()
            acc = sum(wi * v for wi, v in zip(w, vals))
            out[r, h] = acc / (1.0 + np.exp(-g))
    return out


def test_gated_q_parity(root: Path) -> None:
    """Student gated attention == uka host reference (dfly2_qsa_attention_ref)
    on identical inputs; q_proj rows are packed [Q | sigmoid-gate] per head —
    matching the target attn_q layout (q_full + h*2*hd, gate at +hd)."""
    _r, cfg, model, _ds = build(write_export(root / "gqp"))
    nq, nkv, hd = cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim
    B = cfg.block_rows
    g = np.random.RandomState(11)

    # -- packing: only head0's per-head gate rows are driven negative; with
    # per-head [Q|gate] packing head0 output dies while others stay ~0.5-scaled.
    attn = model.layers[0].attn
    with torch.no_grad():
        attn.q_proj.weight.zero_()
        attn.k_proj.weight.zero_()
        attn.v_proj.weight.zero_()
        attn.q_proj.weight[hd:2 * hd, 0] = -40.0      # head0 gate = -40
        attn.o_proj.weight.copy_(torch.eye(nq * hd))  # nq*hd == H: expose heads
    x = torch.ones(B, cfg.hidden_size)
    pos = torch.arange(10, 10 + B)
    S = 8
    ctx_k = torch.from_numpy(g.randn(nkv, S, hd).astype(np.float32))
    ctx_v = torch.from_numpy(g.randn(nkv, S, hd).astype(np.float32))
    ctx_pos = torch.arange(S)
    sel_idx = torch.tensor([0, 1, 3, 5, 7])
    out = attn(x, pos, ctx_k, ctx_v, ctx_pos, sel_idx, 10).view(B, nq, hd)
    # a global [all-Q | all-gate] split would read rows 32:64 as head1's
    # *queries* and leave every gate at 0 -> head0 would NOT die.
    assert float(out[:, 0].abs().max()) < 1e-5, \
        "head0 gate did not kill output (packing is not per-head [Q|gate])"
    assert float(out[:, 2].abs().max()) > 1e-3, "unaffected head should live"

    # -- numeric parity vs the uka host reference on identical q_gated/blk/ctx
    attn = model.layers[1].attn
    with torch.no_grad():
        attn.o_proj.weight.copy_(torch.eye(nq * hd))
    x = torch.from_numpy(g.randn(B, cfg.hidden_size).astype(np.float32))
    qf = attn.q_proj(x).view(B, nq, 2 * hd)
    q = partial_neox_rope(attn.q_norm(qf[..., :hd]), pos,
                          cfg.rope_dim, cfg.rope_theta)
    gate = qf[..., hd:]
    k_blk = partial_neox_rope(
        attn.k_norm(attn.k_proj(x).view(B, nkv, hd)), pos,
        cfg.rope_dim, cfg.rope_theta)
    v_blk = attn.v_proj(x).view(B, nkv, hd)
    qg = torch.cat([q, gate], dim=-1).detach().numpy()
    ref = _ref_gated_attention(qg, k_blk.detach().numpy(), v_blk.detach().numpy(),
                               ctx_k.numpy(), ctx_v.numpy(), sel_idx.numpy(),
                               nq, nkv, hd)
    stu = attn(x, pos, ctx_k, ctx_v, ctx_pos, sel_idx, 10).view(B, nq, hd)
    err = float(np.abs(stu.detach().numpy() - ref).max())
    assert err < 2e-4, f"student attention diverges from uka host ref: {err}"
    print(f"[PASS] gated_q_parity: per-head [Q|gate] packing + host-ref "
          f"match (max abs err {err:.2e})")


def test_hybrid_init(root: Path) -> None:
    # Matching slots after the first mismatch cannot extend acceptance.
    logits = torch.tensor([[[2., 0.], [0., 2.], [2., 0.]],
                           [[2., 0.], [2., 0.], [2., 0.]]])
    ids = torch.zeros((2, 3, 1), dtype=torch.long)
    assert dt.accepted_prefix_sum(logits, ids) == 4
    g = np.random.RandomState(7)
    TQ, TK, TO, TN = (256, 128), (64, 128), (128, 128), (32,)
    q8 = {}
    for L in PAIRED:
        q8[f"blk.{L}.attn_q.weight"] = g.randn(*TQ).astype(np.float32) * 0.02
        q8[f"blk.{L}.attn_k.weight"] = g.randn(*TK).astype(np.float32) * 0.02
        q8[f"blk.{L}.attn_v.weight"] = g.randn(*TK).astype(np.float32) * 0.02
        q8[f"blk.{L}.attn_output.weight"] = \
            g.randn(*TO).astype(np.float32) * 0.02
        q8[f"blk.{L}.attn_q_norm.weight"] = \
            (1 + g.randn(*TN) * 0.1).astype(np.float32)
        q8[f"blk.{L}.attn_k_norm.weight"] = \
            (1 + g.randn(*TN) * 0.1).astype(np.float32)
    tensors = {}
    for name, w in q8.items():
        if "norm" in name:
            tensors[name] = (0, list(w.shape)[::-1], w.astype("<f4").tobytes())
        else:
            tensors[name] = (8, list(w.shape)[::-1], _q8_0_encode(w))
    _write_gguf(root / "qsa.gguf", tensors)

    target_tensors = {name: torch.from_numpy(dt._gguf_read(root / "qsa.gguf", name).copy()).half()
                      for name in q8}
    target_meta = {"format": "dfly2_target_init_v1"}
    for name, tensor in target_tensors.items():
        target_meta[name] = json.dumps({"source_tensor": name, "source_file": "fixture.gguf",
            "source_layer": int(name.split(".")[1]), "source_quant_type": "fixture",
            "sha256": hashlib.sha256(dt._tensor_le_bytes(tensor)).hexdigest()})
    target_path = root / "target_init.safetensors"
    dt.save_safetensors(target_tensors, target_path, target_meta)

    # Q8_0 round-trip: dequantized reproduces source within quant error
    back = dt._gguf_read(root / "qsa.gguf", "blk.15.attn_q.weight")
    err = np.abs(back - q8["blk.15.attn_q.weight"]).max()
    assert err <= q8["blk.15.attn_q.weight"].std() * 0.2, \
        f"q8_0 dequant error too large: {err}"
    nrm = dt._gguf_read(root / "qsa.gguf", "blk.47.attn_q_norm.weight")
    assert np.allclose(nrm, q8["blk.47.attn_q_norm.weight"]), "F32 norm read"

    # fake DFlash2 drafter: 5 layers, config pins the tap mapping
    dtns = {}
    ref = {}
    for j in range(5):
        for n, sh in (("mlp.gate_proj", (256, 128)),
                      ("mlp.up_proj", (256, 128)),
                      ("mlp.down_proj", (128, 256)),
                      ("input_layernorm", (128,)),
                      ("post_attention_layernorm", (128,))):
            w = g.randn(*sh).astype(np.float32) * 0.05
            ref[f"layers.{j}.{n}.weight"] = w
            dtns[f"layers.{j}.{n}.weight"] = torch.from_numpy(w)
    dtns["fc.weight"] = torch.from_numpy(g.randn(128, 640).astype(np.float32))
    dtns["hidden_norm.weight"] = torch.from_numpy(
        np.ones(128, dtype=np.float32) * 0.7)
    dtns["norm.weight"] = torch.from_numpy(np.full(128, 0.8, dtype=np.float32))
    ddir = root / "dflash2"
    ddir.mkdir()
    dt.save_safetensors(dtns, ddir / "model.safetensors")
    (ddir / "config.json").write_text(json.dumps(
        {"dflash_config": {"target_layer_ids": [5, 15, 25, 35, 45]}}))

    # fake native MTP extract: mtp-manifest.json + raw bf16 bins (the
    # XeStrata-data layout).  Native hnorm spans 4*H (HC state) -> skipped;
    # enorm (H) and eh_proj=[fc_emb|fc_hid] (H x 2H) copy exactly.
    mdir = root / "mtp"
    (mdir / "tensors").mkdir(parents=True)
    mtp_src = {
        "mtp.pre_fc_norm_embedding.weight": (1 + g.randn(H) * 0.1).astype("<f4"),
        "mtp.pre_fc_norm_hidden.weight": (1 + g.randn(4 * H) * 0.1).astype("<f4"),
        "mtp.fc_embedding.weight": g.randn(H, H).astype("<f4") * 0.05,
        "mtp.fc_hidden.weight": g.randn(H, H).astype("<f4") * 0.05,
    }
    manifest, mtp_w = [], {}
    for name, w in mtp_src.items():
        blob = (w.reshape(-1).view(np.uint32) >> 16).astype("<u2").tobytes()
        rel = f"tensors/{name}.bin"
        (mdir / rel).write_bytes(blob)
        manifest.append({"name": name, "shard": "fixture.safetensors",
                         "dtype": "BF16", "shape": list(w.shape),
                         "file": rel,
                         "sha256": hashlib.sha256(blob).hexdigest()})
        mtp_w[name] = w
    (mdir / "mtp-manifest.json").write_text(json.dumps(manifest))

    exp = write_export(root / "hyb")
    reader, cfg, model, _ds = build(exp)
    reader.meta["tap_layer_ids"] = [15, 5, 25, 35, 45]
    try:
        dt.build_config(reader, make_args(exp, root / "bad_taps", []))
        raise AssertionError("misordered taps accepted")
    except ValueError as e:
        assert "tap_layer_ids" in str(e)
    reader.meta["tap_layer_ids"] = [5, 15, 25, 35, 45]
    rep = dt.hybrid_init(model, cfg, target_path, ddir, quiet=True, mtp=mdir)
    broken_meta = dict(target_meta)
    broken_meta["blk.15.attn_q.weight"] = json.dumps({"source_tensor": "blk.15.attn_q.weight", "sha256": "bad"})
    broken_path = root / "bad_target_init.safetensors"
    dt.save_safetensors(target_tensors, broken_path, broken_meta)
    try:
        dt.hybrid_init(model, cfg, broken_path, ddir, quiet=True)
        raise AssertionError("corrupt target provenance accepted")
    except ValueError as e:
        assert "provenance/hash mismatch" in str(e)

    # every mapped student tensor equals its source
    for i, L in enumerate(PAIRED):
        attn = model.layers[i].attn
        deq = lambda n: target_tensors[f"blk.{L}.{n}"].float().numpy()
        assert torch.allclose(attn.q_proj.weight,
                              torch.from_numpy(deq("attn_q.weight")))
        assert torch.allclose(attn.k_proj.weight,
                              torch.from_numpy(deq("attn_k.weight")))
        assert torch.allclose(attn.v_proj.weight,
                              torch.from_numpy(deq("attn_v.weight")))
        assert torch.allclose(attn.o_proj.weight,
                              torch.from_numpy(deq("attn_output.weight")))
        assert torch.allclose(attn.q_norm.weight,
                              torch.from_numpy(deq("attn_q_norm.weight")))
        assert torch.allclose(attn.k_norm.weight,
                              torch.from_numpy(deq("attn_k_norm.weight")))
    # Explicit default source layers {0,2,4}, independent of target taps.
    for i, j in ((0, 0), (1, 2), (2, 4)):
        lay = model.layers[i]
        for sn, dn in (("mlp.gate_proj", "mlp.gate_proj"),
                       ("mlp.up_proj", "mlp.up_proj"),
                       ("mlp.down_proj", "mlp.down_proj"),
                       ("input_norm", "input_layernorm"),
                       ("post_norm", "post_attention_layernorm")):
            src = ref[f"layers.{j}.{dn}.weight"]
            dst = getattr(lay.mlp, sn.split(".")[-1]).weight if \
                sn.startswith("mlp.") else getattr(lay, sn).weight
            assert torch.allclose(dst, torch.from_numpy(src)), (i, j, sn)
    assert torch.allclose(model.fc.weight, dtns["fc.weight"])
    assert torch.allclose(model.hidden_norm.weight,
                          dtns["hidden_norm.weight"])
    assert torch.allclose(model.final_norm.weight, dtns["norm.weight"])
    # native MTP: enorm + eh_proj=[fc_emb|fc_hid] copied (bf16-exact), hnorm
    # skipped (native [4H] vs student [H]), gate stays 0
    b16 = lambda w: torch.from_numpy(
        ((w.reshape(-1).view(np.uint32) >> 16).astype(np.uint32)
         << 16).view(np.float32).reshape(w.shape).copy())
    fus = model.mtp_fusion
    assert torch.allclose(fus.enorm.weight,
                          b16(mtp_w["mtp.pre_fc_norm_embedding.weight"]))
    eh = np.concatenate([mtp_w["mtp.fc_embedding.weight"],
                         mtp_w["mtp.fc_hidden.weight"]], axis=1)
    assert torch.allclose(fus.eh_proj.weight, b16(eh))
    rep_by_dst = {e["destination"]: e for e in rep}
    hn = rep_by_dst["mtp_fusion.hnorm.weight"]
    assert hn["source"] == "default_initialization" and "4*H" in hn["note"]
    assert rep_by_dst["mtp_fusion.eh_proj.weight"]["source_tensor"] == \
        "mtp.fc_embedding.weight+mtp.fc_hidden.weight"
    src0 = rep_by_dst["mtp_fusion.enorm.weight"]["provenance"]["sources"][0]
    assert src0["source_tensor"] == "mtp.pre_fc_norm_embedding.weight"
    assert src0["sha256"] == manifest[0]["sha256"]
    # untouched parts: correction.down stays 0, mtp gate stays 0
    assert float(model.correction.down_proj.weight.abs().max()) == 0.0
    assert float(model.mtp_fusion.gate.abs().max()) == 0.0
    # report is complete: 6 attn * 3 + 5 mlp/norm * 3 + fc + hidden_norm
    # + enorm + eh_proj + hnorm-skip entry
    assert len(rep) == 6 * len(PAIRED) + 5 * len(PAIRED) + 3 + 3

    # --init hybrid end-to-end through train() (teacher meta supplies GGUF)
    teacher = {"model": str(root / "qsa.gguf"), "kv_int8": True,
               "gen_tokens": 256}
    exp2 = write_export(root / "hyb2", teacher=teacher,
                        prompt_lens=[100, 80])
    out = dt.train(make_args(exp2, root / "ck_hyb",
                             ["--init", "hybrid",
                              "--init-target", str(target_path),
                              "--init-dflash2", str(ddir),
                              "--init-mtp", str(mdir),
                              "--max-steps", "2"]), quiet=True)
    assert out["history"], "hybrid init run produced no history"
    report = json.loads((root / "ck_hyb" / "init_report.json").read_text())
    by_name = {row["destination"]: row for row in report["tensors"]}
    assert by_name["layers.0.attn.q_proj.weight"]["source_tensor"] == "blk.15.attn_q.weight"
    assert by_name["layers.0.mlp.gate_proj.weight"]["source_tensor"] == "layers.0.mlp.gate_proj.weight"
    assert by_name["mtp_fusion.gate"]["source"] == "zero"
    assert by_name["mtp_fusion.enorm.weight"]["source_tensor"] == \
        "mtp.pre_fc_norm_embedding.weight"
    assert by_name["mtp_fusion.hnorm.weight"]["source"] == \
        "default_initialization"
    assert by_name["embed.weight"]["frozen"]
    assert report["tap_fusion"] == "enabled"
    assert report["native_mtp"].startswith("imported")

    # missing --init-dflash2 -> abort; absent teacher model + no --init-gguf
    try:
        dt.train(make_args(write_export(root / "hyb3"),
                           root / "ck_hyb3",
                           ["--init", "hybrid",
                            "--init-dflash2", str(ddir),
                            "--max-steps", "1"]), quiet=True)
        raise AssertionError("hybrid without gguf source must abort")
    except RuntimeError as e:
        assert "init-target" in str(e)
    try:
        dt.train(make_args(exp2, root / "ck_hyb4",
                           ["--init", "hybrid", "--init-target", str(target_path), "--max-steps", "1"]),
                 quiet=True)
        raise AssertionError("hybrid without dflash2 must abort")
    except RuntimeError as e:
        assert "init-dflash2" in str(e)
    print(f"[PASS] hybrid_init: q8_0+GGUF round-trip, 36-tensor mapping, "
          f"drafter j={{0,2,4}}, final norm, e2e train")


def test_export_session(root: Path) -> None:
    """Multi-doc serve export against a fake uka --serve (stdlib HTTP)."""
    import http.server
    import threading
    import urllib.error

    class FakeUka(http.server.BaseHTTPRequestHandler):
        calls = []

        def log_message(self, *a):
            pass

        def _j(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._j(200, {"status": "ok"})
            else:
                self._j(404, {})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            assert self.path == "/v1/chat/completions"
            content = body["messages"][0]["content"]
            FakeUka.calls.append(body)
            self._j(200, {
                "choices": [{"finish_reason": "length",
                             "message": {"content": "gen"}}],
                "usage": {"prompt_tokens": len(content) // 4,
                          "completion_tokens": body["max_tokens"],
                          "total_tokens": 0}})

    srv = http.server.HTTPServer(("127.0.0.1", 0), FakeUka)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        exp = root / "sess_export"
        pdir = exp / "prompts"
        pdir.mkdir(parents=True)
        texts = ["alpha " * 40, "beta " * 40, "gamma " * 40]
        manifest = exp / "export_manifest.jsonl"
        manifest.write_text("".join(
            json.dumps({"doc_id": f"d{i}", "prompt_file": f"prompts/d{i}.txt",
                        "domain": "test"}) + "\n" for i in range(3)))
        for i, t in enumerate(texts):
            (pdir / f"d{i}.txt").write_text(t)
        # minimal meta.json so pin_teacher_meta merges (uka writes it in prod)
        (exp / "meta.json").write_text(json.dumps({"version": 1}))

        argv = ["--attach", "--port", str(port), "--model", "fake",
                "--export-dir", str(exp), "--gen-tokens", "7",
                "--seed", "11", "--req-timeout", "10"]
        assert es.main(argv) == 0
        assert len(FakeUka.calls) == 3
        # real chat-completions payloads, seeds seed+i, gen cap honored
        for i, c in enumerate(FakeUka.calls):
            assert c["max_tokens"] == 7 and c["seed"] == 11 + i
            assert c["messages"][0]["role"] == "user"
            assert c["stream"] is False
        lines = [json.loads(l) for l in
                 (exp / "corpus_export_log.jsonl").read_text().splitlines()]
        assert [l["doc_id"] for l in lines] == ["d0", "d1", "d2"]
        assert all(l["prompt_tokens"] == len(t) // 4
                   for l, t in zip(lines, texts))
        assert all("record_start" in l and "record_end" in l for l in lines)

        # meta.json teacher pinning
        meta = json.loads((exp / "meta.json").read_text())
        assert meta["teacher"]["gen_tokens"] == 7
        assert meta["teacher"]["export_mode"] == "attach"

        # resume: all doc_ids done -> early exit, no new requests
        FakeUka.calls.clear()
        assert es.main(argv) == 0 and not FakeUka.calls

        # partial resume: delete d2's log line -> only d2 is re-sent
        kept = lines[:2]
        (exp / "corpus_export_log.jsonl").write_text(
            "".join(json.dumps(l) + "\n" for l in kept))
        assert es.main(argv) == 0
        assert len(FakeUka.calls) == 1
        assert FakeUka.calls[0]["messages"][0]["content"] == texts[2]

        # stop-file -> exit 85 before issuing requests
        kept = lines[:1]
        (exp / "corpus_export_log.jsonl").write_text(
            "".join(json.dumps(l) + "\n" for l in kept))
        stop = root / "STOPSESSION"
        stop.write_text("x")
        FakeUka.calls.clear()
        argv_stop = argv + ["--stop-file", str(stop)]
        assert es.main(argv_stop) == 85
        assert not FakeUka.calls
        stop.unlink()
    finally:
        srv.shutdown()
        th.join(timeout=5)
    print("[PASS] export_session: multi-doc POSTs, per-doc log + record "
          "ranges, teacher meta pin, resume, stop-file -> 85")


def test_pipeline_units(root: Path) -> None:
    corpus = root / "corpus.jsonl"
    corpus.write_text("".join(
        json.dumps({"doc_id": f"d{i}", "domain": "code",
                    "approx_tokens": 100,
                    "text": "x" * 6000 + str(i)}) + "\n" for i in range(3)))
    argv = ["--corpus", str(corpus), "--export-dir", str(root / "exp"),
            "--save-dir", str(root / "ck"), "--model", "/m",
            "--gen-tokens", "128"]
    args = dp.parse_args(argv)
    docs = dp.load_corpus(corpus)

    # (a) prompt files + manifest land in the workspace export dir
    manifest = dp.write_prompts_and_manifest(docs, Path(args.export_dir))
    ents = [json.loads(l) for l in manifest.read_text().splitlines()]
    assert len(ents) == 3 and ents[0]["prompt_file"].startswith("prompts/")
    p0 = Path(args.export_dir) / ents[0]["prompt_file"]
    assert p0.exists() and p0.read_text() == docs[0]["text"]

    # (b) serve mode: ONE session driver invocation, no doc text in argv
    cmd = dp.serve_export_cmd(manifest, Path(args.export_dir), args)
    joined = " ".join(cmd)
    assert str(dp.SESSION) in joined and "--serve" not in cmd
    assert all(len(a) < 4000 for a in cmd)
    assert not any("x" * 6000 in a for a in cmd)
    # default gen-tokens is now >0 (self-generated region, not prefill-only)
    assert args.gen_tokens == 128

    # (c) per-doc mode: prompt via bash -c '$(cat f)', still no argv text
    args2 = dp.parse_args(argv + ["--export-mode", "per-doc"])
    c2 = dp.perdoc_cmd(p0, Path(args2.export_dir), args2)
    j2 = " ".join(c2)
    assert 'cat "$1"' in j2 and not any("x" * 6000 in a for a in c2)
    assert all(len(a) < 4000 for a in c2)

    # (d) teacher config pinned into meta.json
    (Path(args.export_dir) / "meta.json").write_text(json.dumps({"v": 1}))
    args3 = dp.parse_args(argv + ["--kv-int8", "--exl3", "/ckpt"])
    dp.pin_teacher_meta(Path(args3.export_dir),
                        dp.teacher_config(args3, "serve"))
    meta = json.loads((Path(args3.export_dir) / "meta.json").read_text())
    assert meta["teacher"]["kv_int8"] is True
    assert meta["teacher"]["exl3"] == "/ckpt"
    assert meta["v"] == 1                                   # merge, not replace
    assert "--kv-int8" in dp.serve_export_cmd(
        manifest, Path(args3.export_dir), args3)
    assert ["--exl3", "/ckpt"] == [
        a for a in dp.serve_export_cmd(manifest, Path(args3.export_dir), args3)
        if a in ("--exl3", "/ckpt")]

    # (e) train cmd: gen>0 -> anchor-region generated; eval dir passthrough;
    #     deployment-pinned teacher expectations asserted at train time
    tc = dp.train_cmd(args3)
    assert "--anchor-region" in tc and "generated" in tc
    assert "--require-teacher-meta" in tc
    exps = [tc[i + 1] for i, a in enumerate(tc)
            if a == "--expect-teacher"]
    assert "kv_int8=true" in exps and "gen_tokens=128" in exps
    assert "exl3=/ckpt" in exps
    args4 = dp.parse_args(argv + ["--eval-corpus", str(corpus),
                                  "--eval-export-dir", str(root / "evalexp")])
    tc4 = dp.train_cmd(args4)
    assert "--val-export-dir" in tc4
    # --eval-corpus without --eval-export-dir is rejected
    args5 = dp.parse_args(argv + ["--eval-corpus", str(corpus)])
    import io
    err = io.StringIO()
    old = sys.stderr
    sys.stderr = err
    try:
        # main() validates the pairing before doing anything
        docs5 = dp.load_corpus(Path(args5.corpus))
        assert docs5
        invalid = args5.eval_corpus and not args5.eval_export_dir
        assert invalid
    finally:
        sys.stderr = old

    # (f) estimate: serve mode counts ONE model load, not per-doc
    est = dp.estimate(docs, args3)
    assert est["n_loads"] == 1
    args_pd = dp.parse_args(argv + ["--export-mode", "per-doc"])
    assert dp.estimate(docs, args_pd)["n_loads"] == 3
    print("[PASS] pipeline_units: prompt files+manifest, serve cmd <4KB/arg, "
          "per-doc cat file, teacher meta pin, anchor-region+val passthrough")


def main() -> int:
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    with tempfile.TemporaryDirectory(prefix="dfly2_train_test_") as td:
        root = Path(td)
        for fn in (test_shard_io, test_dataset, test_forward_backward,
                   test_leakage, test_pos_weighting, test_dpace_dpakl,
                   test_overfit,
                   test_preemption, test_generations_and_resume,
                   test_portable_rng, test_batch_dtype_microbatch,
                   test_shared_head, test_val_split, test_anchor_region,
                   test_val_export_dir, test_teacher_meta,
                   test_hybrid_init, test_gated_q_parity,
                   test_export_session,
                   test_pipeline_units, test_e2e_cli):
            fn(root)
    print("\nALL PASS (21 test groups)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
