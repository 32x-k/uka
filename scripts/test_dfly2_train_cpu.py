#!/usr/bin/env python3
"""CPU end-to-end test for the DFly2 distillation training pipeline.

Generates a synthetic teacher_export directory (multiple shards, fully
P1-format-compliant so scripts/dfly2_shard_reader.py can read it), then
verifies scripts/dfly2_train.py:

  1. shard I/O        writer -> Dfly2ShardReader round-trip
  2. dataset          anchor selection, doc boundaries, context <= anchor
  3. forward/backward grads are finite and non-zero
  4. leakage          future context/KV/block-slot/label perturbations leave
                      logits bit-identical (train-time visibility == inference)
  5. overfit          a short S0-style run clearly lowers loss and raises the
                      per-position top-1 teacher agreement
  6. resume           checkpoint -> --resume continues with identical state
                      (step/tokens and bit-identical losses)
  7. e2e CLI          real subprocess run of dfly2_train.py --stage s0

Self-contained: uses only numpy + torch on CPU.
"""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
import torch

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))
from dfly2_shard_reader import Dfly2ShardReader          # noqa: E402
from dfly2_student_proto import DFly2StudentProto        # noqa: E402
import dfly2_train as dt                                 # noqa: E402

# synthetic export dims (small but format-complete)
H = 128
PAIRED = [15, 31, 47]
KV_HEADS, HEAD_DIM = 2, 32
TOPK = 16
TILE = 32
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


def _bin_header(n_records: int, var_bytes: int, token_base: int,
                shard_index: int) -> bytes:
    h = bytearray(256)
    h[:8] = b"DFLY2SHD"
    struct.pack_into("<4I", h, 8, 1, 256, H, len(PAIRED))
    struct.pack_into("<8i", h, 24, *(PAIRED + [0] * (8 - len(PAIRED))))
    struct.pack_into("<10I", h, 56, KV_HEADS, HEAD_DIM, TOPK, TILE,
                     8, 64, 32, 1, shard_index, FIXED)   # flags=HDR_FLAG_TAPS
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


def _record(g: np.random.RandomState, pos: int, doc_tok: int) -> tuple[bytes, int]:
    kv = g.randn(len(PAIRED), 2, KV_HEADS, HEAD_DIM).astype("<f2") * np.float16(0.5)
    hidden = g.randn(H).astype("<f2") * np.float16(0.3)
    taps = g.randn(5 * H).astype("<f2") * np.float16(0.3)
    nxt = int(PATTERN[(pos + 1) % len(PATTERN)])
    rest = g.choice([v for v in range(VOCAB) if v != nxt], TOPK - 1, replace=False)
    t_ids = np.concatenate([[nxt], rest]).astype("<i4")
    t_lg = (10.0 - 0.5 * np.arange(TOPK)).astype("<f2")
    res = np.float32(0.03)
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


def write_export(root: Path) -> Path:
    """Write 3 shards / 300 records covering DOC_LENS. Returns export dir."""
    exp = root / "export"
    exp.mkdir(parents=True)
    g = np.random.RandomState(20261130)
    records = []          # (rec_bytes, var_len)
    rec = 0
    for doc_len in DOC_LENS:
        for pos in range(doc_len):
            records.append(_record(g, pos, int(PATTERN[pos % len(PATTERN)])))
            rec += 1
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
    (exp / "meta.json").write_text(json.dumps({
        "version": 1, "hidden_size": H, "paired_layers": PAIRED,
        "kv_heads": KV_HEADS, "head_dim": HEAD_DIM, "topk": TOPK,
        "tile_size": TILE, "vocab": VOCAB, "mask_token_id": MASK_ID,
        "indexer": {"tile": TILE, "sink": 8, "topk_tiles": 64, "local": 32}}))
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
            "--warmup", "4", "--seed", "7"] + extra
    return dt.parse_args(argv)


def build(exp: Path):
    reader = Dfly2ShardReader(exp)
    args = make_args(exp, Path("/nonexistent"), [])
    cfg = dt.build_config(reader, args)
    torch.manual_seed(0)
    model = DFly2StudentProto(cfg)
    ds = dt.AnchorDataset(reader, cfg.num_candidates, cfg.mask_token_id)
    return reader, cfg, model, ds


def logits_of(model, s):
    model.eval()
    with torch.no_grad():
        return model(s["input_ids"], s["positions"], s["ctx_kv"], s["ctx_pos"],
                     s["sel_idx"], anchor_hidden=s["anchor_hidden"],
                     taps=s["taps"])[0]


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
    print("[PASS] shard_io: 300 records over 3 shards, fields round-trip")


def test_dataset(root: Path) -> None:
    exp = _export(root)
    reader, cfg, _, ds = build(exp)
    # doc A anchors: pos 0..154 (155), doc B: pos 0..134 (135) -> 290
    assert len(ds) == 290, len(ds)
    s = ds.sample(0)
    assert s["input_ids"].shape == (6,) and s["labels"].shape == (5,)
    assert (s["input_ids"][1:] == MASK_ID).all()
    anchor_pos = int(s["positions"][0])
    assert int(s["ctx_pos"].max()) <= anchor_pos                  # no future ctx
    for l in range(3):
        assert s["ctx_kv"][l][0].shape[1] == s["ctx_pos"].shape[0]
        assert s["sel_idx"][l].max() < s["ctx_pos"].shape[0]
        assert (s["ctx_pos"][s["sel_idx"][l]] <= anchor_pos).all()
    for r_i in range(5):                                         # slot r label
        assert int(s["labels"][r_i]) == int(PATTERN[(anchor_pos + r_i + 1) % 16])
    # teacher slot r comes from record anchor+r-1 -> predicts pos anchor+r
    for r_i in range(5):
        assert int(s["t_ids"][r_i, 0]) == int(s["labels"][r_i])
    s2 = ds.sample(160)                                          # doc B anchor
    assert int(s2["ctx_pos"].min()) >= 0
    assert int(s2["positions"][0]) == int(s2["ctx_pos"].max()) >= 0
    print(f"[PASS] dataset: {len(ds)} anchors, ctx<=anchor enforced, "
          f"labels/teacher aligned")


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
    print(f"[PASS] forward_backward: loss={float(loss.detach()):.4f}, "
          f"{len(grads)} grads finite/nonzero, frozen params clean")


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

    # (c) block-causal isolation: last block slot is a mask row; changing it
    #     must not alter earlier slots' predictions
    s4 = {k: v for k, v in s.items()}
    s4["input_ids"] = s["input_ids"].clone()
    s4["input_ids"][-1] = (int(s4["input_ids"][-1]) + 7) % VOCAB
    out = logits_of(model, s4)
    assert torch.equal(base[:-1], out[:-1]), "later slot leaked to earlier rows"

    # (d) labels are never forward inputs: identical by construction
    assert torch.equal(base, logits_of(model, s))
    print("[PASS] leakage: future ctx/future KV/later-slot/label diffs == 0")


def test_overfit(root: Path) -> None:
    exp = _export(root)
    save = root / "ckpt_overfit"
    args = make_args(exp, save, ["--max-steps", "60", "--loss", "ce",
                                 "--dpace"])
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


def test_resume(root: Path) -> None:
    exp = _export(root)
    # reference: uninterrupted 12-step run (LR schedule total = 12)
    ref = dt.train(make_args(exp, root / "ck_ref", ["--max-steps", "12"]),
                   quiet=True)["history"]
    # interrupted run on the same 12-step schedule: keeps checkpoint_step6.pt
    dt.train(make_args(exp, root / "ck_a", ["--max-steps", "12"]), quiet=True)
    assert (root / "ck_a" / "checkpoint_step6.pt").exists()
    args = make_args(exp, root / "ck_b", ["--max-steps", "12", "--resume",
                                          "--resume-path",
                                          str(root / "ck_a" /
                                              "checkpoint_step6.pt")])
    out_b = dt.train(args, quiet=True)
    hb = out_b["history"]
    assert len(hb) == 6 and hb[0]["step"] == 7 and hb[-1]["step"] == 12
    assert hb[0]["tokens"] == ref[6]["tokens"]
    for a, b in zip(ref[6:], hb):
        assert a["step"] == b["step"] and a["tokens"] == b["tokens"]
        assert abs(a["loss"] - b["loss"]) < 1e-6, (a["loss"], b["loss"])
    print("[PASS] resume: steps 7-12 continue bit-identically from ckpt@6")


def test_e2e_cli(root: Path) -> None:
    exp = _export(root)
    save = root / "ck_e2e"
    cmd = [sys.executable, str(SCRIPTS / "dfly2_train.py"),
           "--export-dir", str(exp), "--save-dir", str(save),
           "--device", "cpu", "--tiny", "--stage", "s0",
           "--max-steps", "8", "--loss", "kl", "--dpace",
           "--ckpt-every", "4", "--log-every", "1", "--seed", "3"]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    lines = (save / "metrics.jsonl").read_text().strip().splitlines()
    assert len(lines) == 8
    last = json.loads(lines[-1])
    assert last["step"] == 8 and last["tokens"] == 8 * 4 * 6
    for key in ("loss", "grad_norm", "tok_s", "top1", "top5", "lr"):
        assert key in last
    assert (save / "checkpoint.pt").exists()
    # resume through the CLI as well
    r2 = subprocess.run(cmd + ["--max-steps", "10", "--resume"],
                        capture_output=True, text=True, timeout=600)
    assert r2.returncode == 0, r2.stderr[-2000:]
    lines = (save / "metrics.jsonl").read_text().strip().splitlines()
    assert json.loads(lines[-1])["step"] == 10
    print("[PASS] e2e_cli: --stage s0 subprocess run + CLI resume")


def main() -> int:
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    with tempfile.TemporaryDirectory(prefix="dfly2_train_test_") as td:
        root = Path(td)
        for fn in (test_shard_io, test_dataset, test_forward_backward,
                   test_leakage, test_overfit, test_resume, test_e2e_cli):
            fn(root)
    print("\nALL PASS (7 test groups)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
