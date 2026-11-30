#!/usr/bin/env python3
"""DFly2 local-distillation training driver (Stage S0/S1 gates).

Reads P1 teacher-export shards via scripts/dfly2_shard_reader.py and trains
the DFly2 student defined in scripts/dfly2_student_proto.py on anchor blocks:

  block = [E(anchor), E(mask) x num_candidates]  (B = 1 + C rows)
  slot r predicts the token at position anchor_pos + r (r = 1..C)
  context = per-layer sparse tiles UNION the forced local window (the uka
            indexer local window, default local_tiles * tile_size tokens),
            all at positions <= anchor_pos -- every attended position is in
            each layer's attention mask, so train-time visibility matches
            inference exactly (structural no-future-leakage)

Losses (--loss):  ce  = per-slot CE
                  kl  = teacher top-K KL (full-vocab student softmax, residual bin)
                  lk  = lam*KL + (1-lam)*TV on the top-K+residual subspace,
                        lam = exp(-eta*(1-TV))  (AngelSpec LK)

Per-position weighting (--pos-weighting):
  none      = uniform weights
  pos_decay = DFlash fixed exponential decay: slot r weighted by
              --pos-decay^r (a fixed schedule, NOT D-PACE)
  dpace     = D-PACE (arXiv:2605.18810): per-position weights derived from
              the accepted-length surrogate's log-probability gradient
              contribution, recomputed per sample.  With --loss kl this is
              D-PAKL (paper App. E): weight source a_i = exp(-C_i) and the
              weighted term is C_j itself.  Not defined for --loss lk.
              --dpace-normalize none (default) = paper Eq. (9) unnormalized
              sum; 'block' re-normalizes per block (comparison only)

Shared head: the frozen embed/lm_head are loaded from shared_head.safetensors
(--shared-head, or auto-discovered inside --export-dir) and verified at
startup against the recorded teacher top-K (--head-check-tol).  Training
refuses to start on a missing/mismatched head unless --allow-random-head
(test-only escape hatch, tiny runs only).

Checkpoints are immutable generation directories
<save-dir>/gen_NNNNNN_stepMMMMMM/ holding model.safetensors (model weights),
optim.safetensors (optimizer tensor state), state.json (step/cursor/sched/
scaler/RNG, pure JSON, no pickle) and manifest.json (size + SHA-256 of every
file; written last so a complete manifest == committed generation).  --resume
scans generations newest-first and selects the newest one that passes full
SHA-256 verification, so a torn/corrupt newest generation falls back to the
previous valid one.  GPU RNG is never serialized: it is re-derived
deterministically as SHA-256(base_seed, step) so resumes are portable across
CUDA <-> ROCm (both appear as device.type == "cuda").

Preemption: SIGUSR1 or a pre-created --stop-file is honored at every
optimizer-step boundary: the current generation is written and the process
exits with code 85 (dfly2_pipeline.py propagates 85 as "preempted").

Global batch / throughput: --global-batch-size pins the exact number of
supervised anchors per optimizer step; each micro-batch is one batched
forward (--batch-size anchors, context padded + masked) so the GPU is fed
by a single launch per chunk instead of per-anchor Python loops.  Context
K/V is gathered by one memmap fancy-index per batch (no per-record parsing).
--auto-microbatch pre-measures per-sample VRAM once and picks a safe
micro-batch up-front (preferred over OOM-retry, which fragments ROCm heaps;
OOM handling remains as a last-resort fallback).  grad_accum is always
ceil(global/micro) with the final chunk sized so the effective global batch
stays exactly constant.

Held-out validation: --val-export-dir evaluates on a completely separate
teacher export (e.g. produced from corpus_prep's corpus_eval_*.jsonl split);
otherwise --val-frac holds out whole documents (never sampled for training).
val_loss/val_top1/val_top5 are computed with the active loss + weighting and
logged to metrics.jsonl so small-corpus multi-epoch runs surface overfitting
immediately.  Epoch boundaries are logged explicitly.

Anchor region (--anchor-region): exports made with generation (pipeline
--gen-tokens > 0 over `uka --serve`) carry the chat-template prompt PLUS the
target's own self-generated continuation; corpus_export_log.jsonl records
each doc's prompt_tokens.  "generated" keeps only anchors at positions
>= that doc's prompt boundary, so the student learns to continue the
target's own outputs rather than human text; "all" (default) keeps
everything (correct for prefill-only exports).

Token accounting: the "tokens" counters are *supervised* tokens =
anchors * num_candidates (the C/(C+1) fraction of block rows that actually
carry a loss), and sup_tok_s measures supervised tokens/s.

Metrics are appended as JSONL to --save-dir/metrics.jsonl, including the
active pos_weighting mode and the realized per-position weights.

Example (CPU smoke on synthetic shards):
    python3 scripts/dfly2_train.py --export-dir /tmp/texp --device cpu --tiny \
        --stage s0 --max-steps 20 --save-dir /tmp/ckpt --allow-random-head
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import random
import re
import signal
import struct
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dfly2_shard_reader import Dfly2ShardReader                      # noqa: E402
from dfly2_student_proto import DFly2ProtoConfig, DFly2StudentProto  # noqa: E402

STAGE_TOKENS = {"s0": 10_000, "s1": 100_000}
PREEMPT_EXIT = 85            # scheduler-friendly "preempted, resume me" code


# --------------------------------------------------------------------------- #
# Model config derived from the shard header (+ --tiny shrink for CPU tests)
# --------------------------------------------------------------------------- #


def build_config(reader: Dfly2ShardReader, args) -> DFly2ProtoConfig:
    if reader.has_taps and reader.meta.get("tap_layer_ids") != [5, 15, 25, 35, 45]:
        raise ValueError("tap export must specify ordered tap_layer_ids [5, 15, 25, 35, 45]")
    mask_id = int(reader.meta.get("mask_token_id", args.mask_token_id))
    if not (0 <= mask_id < reader.vocab):
        raise ValueError(f"mask_token_id {mask_id} outside vocab {reader.vocab}")
    nq = 4 if args.tiny else 24
    if nq % reader.kv_heads:
        nq = reader.kv_heads * max(1, nq // reader.kv_heads)
    return DFly2ProtoConfig(
        hidden_size=reader.hidden,
        inter_size=2 * reader.hidden if args.tiny else 7680,
        num_layers=reader.n_paired,
        num_q_heads=nq,
        num_kv_heads=reader.kv_heads,
        head_dim=reader.head_dim,
        rope_dim=min(64, reader.head_dim - reader.head_dim % 2),
        vocab_size=reader.vocab,
        mask_token_id=mask_id,
        num_candidates=args.num_candidates,
        paired_qsa_layers=tuple(reader.paired_layers),
        tile_size=reader.tile_size,
        block_mode=args.block_mode,
        use_tap_fc=reader.has_taps,
        lk_eta=args.lk_eta,
    )


# --------------------------------------------------------------------------- #
# Dataset: anchor samples over teacher-export records
# --------------------------------------------------------------------------- #


def load_doc_prompt_lens(export_dir: str,
                         docs: list[tuple[int, int]]) -> list[int | None]:
    """Per-document prompt lengths from <export-dir>/corpus_export_log.jsonl.

    The export session logs one line per completed doc carrying
    prompt_tokens plus the shard record range [record_start, record_end)
    the doc appended.  Docs are mapped to entries by record range, so a
    torn partial doc left in the shard by a killed run has no entry and
    maps to prompt_len None (its anchors are dropped under
    --anchor-region generated rather than risking a shifted boundary).
    Legacy logs without record ranges fall back to export-order mapping."""
    log = Path(export_dir) / "corpus_export_log.jsonl"
    out: list[int | None] = [None] * len(docs)
    if not log.exists():
        return out
    by_start: dict[int, int | None] = {}
    ordered: list[int | None] = []
    have_ranges = False
    for ln in log.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        try:
            e = json.loads(ln)
        except json.JSONDecodeError:
            continue
        pl = e.get("prompt_tokens")
        pl = int(pl) if isinstance(pl, int) else None
        ordered.append(pl)
        rs = e.get("record_start")
        if isinstance(rs, int):
            have_ranges = True
            by_start[rs] = pl
    if have_ranges:
        for d, (s, _e) in enumerate(docs):
            out[d] = by_start.get(s)
    else:
        for d in range(min(len(ordered), len(docs))):
            out[d] = ordered[d]
    return out


def load_teacher_meta(export_dir: str | Path) -> dict | None:
    """meta.json['teacher'] pinned by dfly2_export_session.py/pipeline."""
    mp = Path(export_dir) / "meta.json"
    if not mp.exists():
        return None
    try:
        t = json.loads(mp.read_text(encoding="utf-8")).get("teacher")
    except (OSError, json.JSONDecodeError):
        return None
    return t if isinstance(t, dict) else None


def _dget(d: dict, dotted: str):
    cur: object = d
    for k in dotted.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return None, False
        cur = cur[k]
    return cur, True


def check_teacher_meta(export_dir: str | Path,
                       expects: list[str], require: bool,
                       quiet: bool = False,
                       label: str = "export") -> dict | None:
    """Assert the export's pinned teacher config matches deployment.

    The student consumes teacher KV/logits, so training on an export made
    with a different quantization/KV/sampling setup silently teaches the
    wrong distribution.  --expect-teacher KEY=VALUE entries are compared
    against meta.json['teacher'] (dotted keys reach nested dicts, values
    are JSON-parsed so true/256/0.7 work); any mismatch aborts.  A missing
    teacher block aborts under --require-teacher-meta or when expectations
    are given; otherwise it only warns (legacy unpinned exports)."""
    teacher = load_teacher_meta(export_dir)
    if teacher is None:
        if require or expects:
            raise RuntimeError(
                f"{label}: {export_dir}/meta.json has no 'teacher' config "
                "-- export was not pinned by dfly2_export_session.py/"
                "dfly2_pipeline.py; refusing to train on an unverified "
                "teacher")
        if not quiet:
            print(f"[warn] {label}: no meta.json['teacher']; teacher "
                  "deployment parity unchecked")
        return None
    if not quiet:
        print(f"teacher[{label}]: mode={teacher.get('export_mode')} "
              f"exl3={teacher.get('exl3')} "
              f"kv_int8={teacher.get('kv_int8')} "
              f"gen_tokens={teacher.get('gen_tokens')} "
              f"max_seq={teacher.get('max_seq')}")
    bad = []
    for kv in expects or []:
        key, sep, val = kv.partition("=")
        if not sep:
            raise ValueError(
                f"--expect-teacher wants KEY=VALUE, got {kv!r}")
        try:
            want = json.loads(val)
        except ValueError:
            want = val
        got, found = _dget(teacher, key.strip())
        if not found or (got != want
                         and str(got).lower() != str(want).lower()):
            bad.append(f"{key}={got!r} (expected {want!r})")
    if bad:
        raise RuntimeError(
            f"{label}: teacher config mismatch vs --expect-teacher: "
            + "; ".join(bad)
            + " -- export must match deployment (student reads teacher KV)")
    return teacher


# --------------------------------------------------------------------------- #
# Dataset continues
# --------------------------------------------------------------------------- #


class AnchorDataset:
    """Indexable view of trainable anchors inside a teacher_export directory.

    A document is a maximal run of records whose position_id increments by 1.
    Anchors are flagged records (anchor_flag) with `num_candidates` following
    records inside the same document; if no record is flagged, positions are
    strided every `block_rows` instead.

    Context visibility: for every paired layer the attended set is
    (sparse-index tiles expanded to positions) UNION (the forced local
    window, i.e. the last `ctx_local` positions <= anchor_pos).  The union is
    deduplicated, so exports whose sparse tiles already cover the local tiles
    produce the same mask -- local context is always attendable, matching
    inference-time visibility.
    """

    def __init__(self, reader: Dfly2ShardReader, num_candidates: int,
                 mask_token_id: int, ctx_local: int | None = None,
                 max_ctx: int = 4096,
                 prompt_lens: list[int | None] | None = None):
        self.reader = reader
        self.C = num_candidates
        self.mask_id = mask_token_id
        # uka indexer local window = local_tiles * tile_size tokens
        self.ctx_local = (ctx_local if ctx_local is not None
                          else reader.shards[0].header["local_tiles"]
                          * reader.tile_size)
        self.max_ctx = max_ctx
        self._mm: list = [None] * len(reader.shards)      # lazy np.memmap
        self._kv_bytes = np.arange(
            reader.n_paired * 2 * reader.kv_heads * reader.head_dim * 2)

        n = len(reader)
        toks = np.empty(n, dtype=np.int64)
        poss = np.empty(n, dtype=np.int64)
        anch = np.zeros(n, dtype=bool)
        base = 0
        for sh in reader.shards:
            with open(sh.bin_path, "rb") as f:
                for j in range(sh.header["n_records"]):
                    f.seek(int(sh.offsets[j]))
                    t, p, a, _ = struct.unpack("<2iBB", f.read(10))
                    toks[base + j], poss[base + j], anch[base + j] = t, p, a
            base += sh.header["n_records"]
        self.toks, self.poss, self.anch = toks, poss, anch

        # document boundaries: position_id must increment by exactly 1
        bounds = np.flatnonzero(np.diff(poss) != 1)
        starts = np.concatenate([[0], bounds + 1])
        ends = np.concatenate([bounds, [n - 1]])
        self.docs = [(int(s), int(e)) for s, e in zip(starts, ends)]

        self.anchors: list[int] = []
        stride = self.C + 1
        for s, e in self.docs:
            flagged = [i for i in range(s, e + 1) if anch[i] and i + self.C <= e]
            if flagged:
                self.anchors.extend(flagged)
            else:
                self.anchors.extend(range(s, e - self.C + 1, stride))
        self._doc_of = np.empty(n, dtype=np.int64)
        for d, (s, e) in enumerate(self.docs):
            self._doc_of[s:e + 1] = d
        # --anchor-region generated: keep only anchors whose position is at
        # or beyond their document's prompt boundary (the generated region),
        # so supervision targets the target's own self-generated tokens.
        # Docs without a prompt-length entry are dropped entirely (their
        # boundary is unknown, so prompt-region anchors could leak in).
        if prompt_lens is not None:
            kept = []
            for i in self.anchors:
                d = int(self._doc_of[i])
                pl = (prompt_lens[d] if d < len(prompt_lens) else None)
                if pl is not None and self.poss[i] >= pl:
                    kept.append(i)
            self.anchors = kept
        self.anchor_doc = self._doc_of[self.anchors]

    def __len__(self) -> int:
        return len(self.anchors)

    # ---- memmap-vectorized KV gather ------------------------------------- #
    # One numpy fancy-index per shard group instead of a per-record Python
    # parse (the previous code called record() for every context position,
    # thousands of Python struct unpacks per sample).

    def _shard_mm(self, s: int) -> np.memmap:
        if self._mm[s] is None:
            self._mm[s] = np.memmap(self.reader.shards[s].bin_path,
                                    dtype=np.uint8, mode="r")
        return self._mm[s]

    def kv_batch(self, rec_idx: np.ndarray) -> np.ndarray:
        """Vectorized context-KV gather: [n, n_paired, 2, n_kv, hd] fp16."""
        r = self.reader
        rec_idx = np.asarray(rec_idx, dtype=np.int64)
        out = np.empty((len(rec_idx), r.n_paired, 2, r.kv_heads, r.head_dim),
                       dtype=np.float16)
        for s, sh in enumerate(r.shards):
            lo = 0 if s == 0 else int(r._cum[s - 1])
            hi = int(r._cum[s])
            m = (rec_idx >= lo) & (rec_idx < hi)
            if not m.any():
                continue
            mm = self._shard_mm(s)
            offs = sh.offsets[rec_idx[m] - lo] + r._o_kv
            idx = offs[:, None] + self._kv_bytes[None, :]
            blk = np.asarray(mm[idx]).view(np.float16)
            out[m] = blk.reshape(-1, r.n_paired, 2, r.kv_heads, r.head_dim)
        return out

    # ---- per-anchor preparation ------------------------------------------ #

    def _prep(self, i: int) -> dict:
        """Shared prep for one anchor record index `i`: returns ctx positions,
        per-layer visible position sets (sparse sel UNION local window), the
        ctx record indices, and the parsed anchor record."""
        r = self.reader
        d0, _ = self.docs[self._doc_of[i]]
        pos0 = int(self.poss[d0])
        anchor_pos = int(self.poss[i])
        rec_i = r.record(i)

        lo = max(pos0, anchor_pos - self.ctx_local + 1)
        local_pos = np.arange(lo, anchor_pos + 1, dtype=np.int64)

        sel_pos: list[np.ndarray] = []
        union = set(local_pos.tolist())
        for l in range(r.n_paired):
            p = r.expand_tiles(rec_i["sparse_tiles"][l], anchor_pos)
            p = p[(p >= pos0) & (p <= anchor_pos)]
            # union with the local window: if the exported tiles already cover
            # it this is a no-op; otherwise local positions become visible.
            p = np.union1d(p, local_pos)
            sel_pos.append(p)
            union.update(p.tolist())
        ctx_positions = np.array(sorted(union), dtype=np.int64)
        if ctx_positions.size > self.max_ctx:
            ctx_positions = ctx_positions[-self.max_ctx:]
        sel_sets = [set(p.tolist()) for p in sel_pos]
        rec_idx = d0 + (ctx_positions - pos0)
        return {"ctx_pos": ctx_positions, "sel_sets": sel_sets,
                "rec_idx": rec_idx, "anchor_pos": anchor_pos, "rec_i": rec_i}

    def sample(self, k: int, device: torch.device | str = "cpu") -> dict:
        """Single-anchor sample (kept for tests/debug; training uses
        sample_batch so anchors run batched)."""
        r = self.reader
        i = self.anchors[k]
        p = self._prep(i)
        ctx_positions, anchor_pos = p["ctx_pos"], p["anchor_pos"]
        idx_of = {int(pp): j for j, pp in enumerate(ctx_positions)}
        sel_idx = [
            torch.tensor(sorted(idx_of[int(pp)] for pp in p["sel_sets"][l]
                                if int(pp) in idx_of), dtype=torch.long)
            for l in range(r.n_paired)
        ]
        kvs = self.kv_batch(p["rec_idx"])              # [S,P,2,nkv,hd]
        ctx_kv = [
            (torch.from_numpy(np.ascontiguousarray(kvs[:, l, 0]).transpose(1, 0, 2)).float(),
             torch.from_numpy(np.ascontiguousarray(kvs[:, l, 1]).transpose(1, 0, 2)).float())
            for l in range(r.n_paired)
        ]

        C = self.C
        teacher = [r.record(i + o) for o in range(C)]
        s = {}
        s["input_ids"] = torch.tensor(
            [int(self.toks[i])] + [self.mask_id] * C, dtype=torch.long)
        s["positions"] = torch.arange(anchor_pos, anchor_pos + C + 1,
                                      dtype=torch.long)
        s["ctx_kv"] = ctx_kv
        s["ctx_pos"] = torch.from_numpy(ctx_positions)
        s["sel_idx"] = sel_idx
        s["anchor_hidden"] = torch.from_numpy(
            p["rec_i"]["final_hidden"].astype(np.float32))
        s["taps"] = (torch.from_numpy(p["rec_i"]["taps"].astype(np.float32))
                     if r.has_taps else None)
        s["labels"] = torch.from_numpy(self.toks[i + 1:i + C + 1].copy())
        s["t_ids"] = torch.from_numpy(
            np.stack([t["topk_ids"].astype(np.int64) for t in teacher]))
        s["t_logits"] = torch.from_numpy(
            np.stack([t["topk_logits"].astype(np.float32) for t in teacher]))
        s["t_res"] = torch.tensor(
            [float(t["residual_mass"]) for t in teacher], dtype=torch.float32)
        return self._to_device(s, device)

    def sample_batch(self, ks: list[int], device: torch.device | str = "cpu") -> dict:
        """Batched sample over anchor indices `ks`: context is padded to the
        longest window and per-layer visibility is carried by boolean masks.

        One memmap gather collects K/V for every anchor's context at once.
        """
        r = self.reader
        b = len(ks)
        preps = [self._prep(self.anchors[k]) for k in ks]
        Smax = max(p["ctx_pos"].size for p in preps)
        all_idx = np.concatenate([p["rec_idx"] for p in preps])
        kvs = self.kv_batch(all_idx)                   # one gather per shard
        C, P, nkv, hd = (self.C, r.n_paired, r.kv_heads, r.head_dim)

        input_ids = np.full((b, C + 1), self.mask_id, dtype=np.int64)
        positions = np.zeros((b, C + 1), dtype=np.int64)
        ctx_pos = np.zeros((b, Smax), dtype=np.int64)
        ctx_masks = [np.zeros((b, Smax), dtype=bool) for _ in range(P)]
        ctx_k = [np.zeros((b, nkv, Smax, hd), dtype=np.float32) for _ in range(P)]
        ctx_v = [np.zeros((b, nkv, Smax, hd), dtype=np.float32) for _ in range(P)]
        anchor_hidden = np.zeros((b, r.hidden), dtype=np.float32)
        taps = np.zeros((b, 5 * r.hidden), dtype=np.float32) if r.has_taps else None
        labels = np.zeros((b, C), dtype=np.int64)
        t_ids = np.zeros((b, C, r.topk), dtype=np.int64)
        t_logits = np.zeros((b, C, r.topk), dtype=np.float32)
        t_res = np.zeros((b, C), dtype=np.float32)

        off = 0
        for e, (k, p) in enumerate(zip(ks, preps)):
            i = self.anchors[k]
            S = p["ctx_pos"].size
            cp = p["ctx_pos"]
            ctx_pos[e, :S] = cp
            kv = kvs[off:off + S]; off += S            # [S,P,2,nkv,hd]
            pos_in_ctx = {int(pp): j for j, pp in enumerate(cp)}
            for l in range(P):
                ctx_k[l][e, :, :S] = kv[:, l, 0].transpose(1, 0, 2).astype(np.float32)
                ctx_v[l][e, :, :S] = kv[:, l, 1].transpose(1, 0, 2).astype(np.float32)
                for pp in p["sel_sets"][l]:
                    j = pos_in_ctx.get(int(pp))
                    if j is not None:
                        ctx_masks[l][e, j] = True
            apos = p["anchor_pos"]
            input_ids[e, 0] = self.toks[i]
            positions[e] = np.arange(apos, apos + C + 1)
            anchor_hidden[e] = p["rec_i"]["final_hidden"].astype(np.float32)
            if r.has_taps:
                taps[e] = p["rec_i"]["taps"].astype(np.float32)
            labels[e] = self.toks[i + 1:i + C + 1]
            for o in range(C):
                t = r.record(i + o)
                t_ids[e, o] = t["topk_ids"].astype(np.int64)
                t_logits[e, o] = t["topk_logits"].astype(np.float32)
                t_res[e, o] = t["residual_mass"]

        s = {
            "input_ids": torch.from_numpy(input_ids),
            "positions": torch.from_numpy(positions),
            "ctx_pos": torch.from_numpy(ctx_pos),
            "ctx_kv": [(torch.from_numpy(ctx_k[l]), torch.from_numpy(ctx_v[l]))
                       for l in range(P)],
            "ctx_masks": [torch.from_numpy(m) for m in ctx_masks],
            "anchor_hidden": torch.from_numpy(anchor_hidden),
            "taps": torch.from_numpy(taps) if r.has_taps else None,
            "labels": torch.from_numpy(labels),
            "t_ids": torch.from_numpy(t_ids),
            "t_logits": torch.from_numpy(t_logits),
            "t_res": torch.from_numpy(t_res),
        }
        return self._to_device(s, device)

    @staticmethod
    def _to_device(s: dict, device) -> dict:
        for k, v in s.items():
            if torch.is_tensor(v):
                s[k] = v.to(device)
            elif isinstance(v, list):
                s[k] = [x.to(device) if torch.is_tensor(x)
                        else tuple(y.to(device) for y in x) for x in v]
        return s


# --------------------------------------------------------------------------- #
# Losses (per-slot vectors; weighting applied by the caller)
# --------------------------------------------------------------------------- #


def per_slot_loss(mode: str, logits: torch.Tensor, labels: torch.Tensor,
                  t_logits: torch.Tensor, t_ids: torch.Tensor,
                  t_res: torch.Tensor, eta: float) -> torch.Tensor:
    """Per-slot loss vector, [... , C].

    logits [..., C, V] student; t_logits/t_ids [..., C, K] teacher top-K,
    t_res [..., C] teacher residual mass outside the top-K.
    """
    logits = logits.float()
    if mode == "ce":
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                             labels.reshape(-1), reduction="none")
        return ce.reshape(labels.shape)
    s_logp = F.log_softmax(logits, dim=-1)
    s_logp_k = s_logp.gather(-1, t_ids)
    s_p_k = s_logp_k.exp()
    t_logp_k = F.log_softmax(t_logits.float(), dim=-1)
    t_p_k = t_logp_k.exp()
    t_res = t_res.float().clamp_min(1e-9)
    s_res = (1.0 - s_p_k.sum(-1)).clamp_min(1e-9)
    kl = (t_p_k * (t_logp_k - s_logp_k)).sum(-1) + t_res * (t_res.log() - s_res.log())
    if mode == "kl":
        return kl
    tv = 0.5 * ((t_p_k - s_p_k).abs().sum(-1) + (t_res - s_res).abs())
    lam = torch.exp(-eta * (1.0 - tv).detach().clamp(0.0, 1.0))
    return lam * kl + (1.0 - lam) * tv


def slot_agreement(logits: torch.Tensor,
                   t_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-slot teacher agreement summed over the batch: returns ([C], [C])."""
    C = logits.shape[-2]
    am = logits.detach().argmax(-1).reshape(-1, C)
    ids = t_ids.reshape(-1, C, t_ids.shape[-1])
    top1 = (am == ids[:, :, 0]).float().sum(0)
    top5 = (am.unsqueeze(-1) == ids[:, :, :5]).any(-1).float().sum(0)
    return top1, top5


def accepted_prefix_sum(logits: torch.Tensor, t_ids: torch.Tensor) -> float:
    """Sum matching greedy prefixes; teacher top-1 agreement proxy, not rollout acceptance."""
    c = logits.shape[-2]
    matches = logits.detach().argmax(-1).reshape(-1, c).eq(
        t_ids.reshape(-1, c, t_ids.shape[-1])[:, :, 0])
    return float(matches.to(torch.int64).cumprod(dim=1).sum())


# --------------------------------------------------------------------------- #
# Per-position loss weighting
# --------------------------------------------------------------------------- #


def pos_decay_weights(C: int, decay: float, device) -> torch.Tensor:
    """DFlash fixed exponential position decay: slot r gets decay^r.

    This is the *fixed* schedule used by DFlash (Eq. 2 of arXiv:2605.18810,
    L_DFlash = sum_j exp(-(j-1)/gamma) (-log q_j)).  It depends only on the
    position index and is NOT the adaptive D-PACE weighting.
    """
    return decay ** torch.arange(C, device=device, dtype=torch.float32)


def dpace_weights(conf: torch.Tensor, alpha: float) -> torch.Tensor:
    """D-PACE per-position weights (arXiv:2605.18810, Sec. 3) from a
    detached per-slot confidence tensor ``conf`` in [0,1] ([..., C]).

    Confidence source depends on the loss variant:

      --loss ce : q_i = draft softmax probability of the token z_i*
                  selected by the target decoding policy at position i —
                  the recorded teacher-emitted label (paper Sec. 3.1
                  surrogate S~ = sum_k prod_{i<=k} q_i, Eq. (4); under
                  greedy verification z_i* equals teacher argmax).
      --loss kl : D-PAKL (paper App. E): a_i = exp(-C_i) with
                  C_i = -sum_x p_i(x) log q_i(x) the teacher->student
                  cross-entropy (teacher_cross_entropy below).

    Sec. 3.3, Eq. (7): asymmetric smoothing applied INSIDE the weight only,
            q~_i = (1 - alpha) * q_i + alpha   (paper default alpha = 0.5)
    Sec. 3.3, Eq. (8): closed-form coefficient
            w_bar_j = sum_{m=j..B} prod_{i<=m} q~_i
            i.e. suffix sums of the prefix products of q~.
    Sec. 3.3, Eq. (9): L = sum_j w_bar_j * L_j with w_bar detached — an
    UNNORMALIZED sum, so confident blocks carry larger total weight
    (default --dpace-normalize none; 'block' re-normalizes per block for
    comparison runs only).
    """
    conf = conf.detach().float().clamp(0.0, 1.0)             # [..., C]
    qt = (1.0 - alpha) * conf + alpha                        # Eq. (7)
    prefix = torch.cumprod(qt, dim=-1)                       # prod_{i<=m} q~_i
    return prefix.flip(-1).cumsum(-1).flip(-1).detach()      # Eq. (8)


def teacher_cross_entropy(logits: torch.Tensor, t_logits: torch.Tensor,
                          t_ids: torch.Tensor, t_res: torch.Tensor
                          ) -> torch.Tensor:
    """Per-slot teacher->student cross-entropy
    C_i = -sum_x p_i(x) log q_i(x) under the same top-K + residual
    approximation as per_slot_loss.

    D-PAKL (arXiv:2605.18810 App. E) uses C_j as the per-position loss and
    a_j = exp(-C_j) as the weight's confidence source."""
    logits = logits.float()
    s_logp = F.log_softmax(logits, dim=-1)
    s_logp_k = s_logp.gather(-1, t_ids)
    t_p_k = F.log_softmax(t_logits.float(), dim=-1).exp()
    t_res = t_res.float().clamp_min(1e-9)
    s_res = (1.0 - s_logp_k.exp().sum(-1)).clamp_min(1e-9)
    return -((t_p_k * s_logp_k).sum(-1) + t_res * s_res.log())


def position_weights(mode: str, C: int, logits: torch.Tensor | None,
                     labels: torch.Tensor | None, args, device,
                     kl_ce: torch.Tensor | None = None) -> torch.Tensor:
    if mode == "pos_decay":
        return pos_decay_weights(C, args.pos_decay, device)
    if mode == "dpace":
        if args.loss == "kl":
            conf = torch.exp(-kl_ce.detach())   # D-PAKL a_i = exp(-C_i)
        else:
            logp = F.log_softmax(logits.detach().float(), dim=-1)
            conf = logp.gather(-1, labels.unsqueeze(-1)).squeeze(-1).exp()
        return dpace_weights(conf, args.dpace_alpha)
    return torch.ones(C, device=device, dtype=torch.float32)


def batch_loss_terms(logits: torch.Tensor, s: dict, args, device,
                     eta: float):
    """(per-slot loss, detached position weights, per-row loss) for a batch.

    --pos-weighting dpace + --loss kl selects D-PAKL (arXiv:2605.18810
    App. E): the weighted term is C_j = -sum_x p_j(x) log q_j(x) itself,
    L = sum_j w_bar_j C_j.  --dpace-normalize none keeps the paper's
    Eq. (9) unnormalized sum (confident blocks carry more total weight);
    'block' divides each block by sum(w) for comparison runs."""
    kl_ce = None
    if args.loss == "kl" and args.pos_weighting == "dpace":
        per = teacher_cross_entropy(logits, s["t_logits"], s["t_ids"],
                                    s["t_res"])
        kl_ce = per
    else:
        per = per_slot_loss(args.loss, logits, s["labels"], s["t_logits"],
                            s["t_ids"], s["t_res"], eta)
    w = position_weights(args.pos_weighting, per.shape[-1], logits,
                         s["labels"], args, device, kl_ce=kl_ce)
    if args.pos_weighting == "dpace" and args.dpace_normalize == "none":
        rows = (per * w).sum(-1)                 # Eq. (9): unnormalized
    else:
        rows = (per * w).sum(-1) / w.sum(-1)
    return per, w, rows


# --------------------------------------------------------------------------- #
# Minimal pure-python safetensors serializer (no pickle, no external package)
# --------------------------------------------------------------------------- #

_ST_WRITE = {torch.float64: "F64", torch.float32: "F32", torch.float16: "F16",
             torch.bfloat16: "BF16", torch.int64: "I64", torch.int32: "I32",
             torch.int16: "I16", torch.int8: "I8", torch.uint8: "U8",
             torch.bool: "BOOL"}
_ST_READ = {"F64": torch.float64, "F32": torch.float32, "F16": torch.float16,
            "BF16": torch.bfloat16, "I64": torch.int64, "I32": torch.int32,
            "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8,
            "BOOL": torch.bool, "U16": torch.int16, "U32": torch.int32,
            "U64": torch.int64}


def _tensor_le_bytes(t: torch.Tensor) -> bytes:
    t = t.detach().cpu().contiguous().reshape(-1)
    if t.dtype == torch.bfloat16:
        raw = t.view(torch.int16).numpy()
    else:
        raw = t.numpy()
    if raw.dtype.byteorder == ">":
        raw = raw.byteswap()
    return raw.tobytes()


def save_safetensors(tensors: dict[str, torch.Tensor], path: Path,
                     metadata: dict | None = None) -> None:
    """Write tensors in the safetensors binary format (JSON header + LE data).

    Compatible with safetensors.torch.save_file for standard layouts.
    """
    header, blobs, off = {}, [], 0
    for name in sorted(tensors):
        t = tensors[name].detach().cpu().contiguous()
        if t.dtype not in _ST_WRITE:
            raise ValueError(f"unsupported dtype {t.dtype} for {name}")
        b = _tensor_le_bytes(t)
        header[name] = {"dtype": _ST_WRITE[t.dtype],
                        "shape": list(t.shape),
                        "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    if metadata:
        header["__metadata__"] = {k: str(v) for k, v in metadata.items()}
    hj = json.dumps(header, separators=(",", ":")).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        f.write(b"".join(blobs))


def load_safetensors(path: Path) -> tuple[dict[str, torch.Tensor], dict]:
    """Read a safetensors file -> (tensors, metadata).  No pickle involved."""
    data = Path(path).read_bytes()
    n = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8:8 + n])
    meta = header.pop("__metadata__", {})
    base = 8 + n
    out = {}
    for name, e in header.items():
        if e["dtype"] not in _ST_READ:
            raise ValueError(f"unsupported safetensors dtype {e['dtype']}")
        s, t = e["data_offsets"]
        raw = torch.frombuffer(bytearray(data[base + s:base + t]),
                               dtype=torch.uint8)
        out[name] = raw.view(_ST_READ[e["dtype"]]).reshape(e["shape"])
    return out, meta


# --------------------------------------------------------------------------- #
# Shared head (frozen embed + lm_head) loading & verify-on-load
# --------------------------------------------------------------------------- #


def resolve_head_path(args) -> Path | None:
    if args.shared_head:
        return Path(args.shared_head)
    auto = Path(args.export_dir) / "shared_head.safetensors"
    return auto if auto.exists() else None


def load_shared_head(model: DFly2StudentProto, path: Path) -> None:
    tensors, meta = load_safetensors(path)
    emb = tensors.get("embed_tokens.weight")
    if emb is None:
        raise RuntimeError(f"{path}: missing 'embed_tokens.weight'")
    tied = str(meta.get("tied_embeddings", "")).lower() in ("1", "true", "yes")
    lm = tensors.get("lm_head.weight")
    if lm is None:
        if not tied:
            raise RuntimeError(
                f"{path}: missing 'lm_head.weight' and no tied_embeddings flag")
        lm = emb
    cfg = model.cfg
    for name, w in (("embed_tokens.weight", emb), ("lm_head.weight", lm)):
        if list(w.shape) != [cfg.vocab_size, cfg.hidden_size]:
            raise RuntimeError(
                f"{path}: {name} shape {list(w.shape)} != "
                f"[{cfg.vocab_size}, {cfg.hidden_size}]")
    with torch.no_grad():
        model.embed.weight.copy_(emb.float())
        model.lm_head.weight.copy_(lm.float())


def verify_head(model: DFly2StudentProto, reader: Dfly2ShardReader,
                n_samples: int, tol: float, min_top1: float,
                rec_ids=None) -> dict:
    """Recompute logits = final_hidden @ lm_head^T for checked records and
    compare against the recorded teacher top-K ids/logits.

    rec_ids restricts which records are checked (e.g. the supervised
    generated region when --anchor-region generated is active); default is
    the first n_samples records.  A record whose stored topk_logits are all
    zero is corrupt (the export's logit slab was never written for it) and
    always fails the check.  Pass criteria: top-1 agreement >= min_top1 AND
    mean |logit error| <= tol — fp16/quantized-GEMV jitter can flip a near-
    tie argmax or add ~0.1 logit error on a few records without the head
    being wrong, so the mean (not the max) is the scale criterion."""
    lm_w = model.lm_head.weight.detach().float().cpu()
    if rec_ids is None:
        rec_ids = range(min(n_samples, len(reader)))
    else:
        rec_ids = list(rec_ids)
        if len(rec_ids) > n_samples:
            step = len(rec_ids) / n_samples
            rec_ids = [rec_ids[int(i * step)] for i in range(n_samples)]
    checked = top1_ok = zero = 0
    max_abs = sum_abs = 0.0
    for i in rec_ids:
        rec = reader.record(i)
        if "topk_ids" not in rec or len(rec["topk_ids"]) == 0:
            continue
        if float(np.abs(rec["topk_logits"]).max()) < 1e-8:
            zero += 1
            continue
        h = torch.from_numpy(rec["final_hidden"].astype(np.float32))
        z = F.linear(h, lm_w)
        k = min(int(len(rec["topk_ids"])), z.numel())
        vals, ids = z.topk(k)
        t_ids = torch.from_numpy(rec["topk_ids"][:k].astype(np.int64))
        t_lg = torch.from_numpy(rec["topk_logits"][:k].astype(np.float32))
        err = (vals - t_lg).abs()
        max_abs = max(max_abs, float(err.max()))
        sum_abs += float(err.mean())
        top1_ok += int(ids[0].item() == t_ids[0].item())
        checked += 1
    if checked == 0:
        raise RuntimeError("head check: no records with teacher top-K logits")
    top1_frac = top1_ok / checked
    mean_abs = sum_abs / checked
    return {"checked": checked, "zero_logit": zero, "max_abs_err": max_abs,
            "mean_abs_err": mean_abs, "top1_match": top1_frac,
            "ok": (zero == 0 and mean_abs <= tol
                   and top1_frac >= min_top1)}


# --------------------------------------------------------------------------- #
# Hybrid warm-start (DFLY2_DISTILL_DESIGN §2.3): attention from the target's
# paired QSA layers, MLP + norms (+ fc) from the public DFlash2 drafter.
#
# Exact tensor-name mapping:
#   student  layers.{i}.attn.{q,k,v}_proj.weight  <- GGUF blk.{L_i}.attn_{q,k,v}.weight   (Q8_0)
#   student  layers.{i}.attn.o_proj.weight        <- GGUF blk.{L_i}.attn_output.weight    (Q8_0)
#   student  layers.{i}.attn.{q,k}_norm.weight    <- GGUF blk.{L_i}.attn_{q,k}_norm.weight (F32)
#   student  layers.{i}.mlp.{gate,up,down}_proj.weight
#                                               <- DFlash2 layers.{j}.mlp.{gate,up,down}_proj.weight (BF16)
#   student  layers.{i}.{input,post}_norm.weight  <- DFlash2 layers.{j}.{input,post_attention}_layernorm.weight
#   student  fc.weight / hidden_norm.weight       <- DFlash2 fc.weight / hidden_norm.weight
#   final_norm.weight <- DFlash2 norm.weight
#   mtp_fusion / correction: random / zero-init (native MTP import pending)
# where L_i = paired_qsa_layers[i] and j is selected by --init-dflash2-layers.
# --------------------------------------------------------------------------- #

_GGML_TYPE_SIZES = {0: ("<f4", 1, 1), 1: ("<f2", 1, 1), 30: ("<u2", 1, 1),
                    8: (None, 34, 32)}          # Q8_0: {f16 d; i8 qs[32]}


def _gguf_skip_value(f, t: int) -> None:
    if t == 8:
        f.read(struct.unpack("<Q", f.read(8))[0])
    elif t == 9:
        et = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            _gguf_skip_value(f, et)
    else:
        f.read({0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
                10: 8, 11: 8, 12: 8}[t])


def _gguf_scan(path: Path) -> dict[str, tuple[int, tuple, int]]:
    """Index one GGUF shard -> {name: (ggml_type, dims, abs_data_offset)}."""
    out = {}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        _ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
        align = 32
        for _ in range(nkv):
            klen = struct.unpack("<Q", f.read(8))[0]
            key = f.read(klen).decode("utf-8", "replace")
            t = struct.unpack("<I", f.read(4))[0]
            if key == "general.alignment" and t == 4:
                align = struct.unpack("<I", f.read(4))[0]
            else:
                _gguf_skip_value(f, t)
        infos = []
        for _ in range(nt):
            name = f.read(struct.unpack("<Q", f.read(8))[0]).decode("utf-8")
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            typ, off = struct.unpack("<IQ", f.read(12))
            infos.append((name, typ, dims, off))
        data_start = (f.tell() + align - 1) // align * align
        for name, typ, dims, off in infos:
            out[name] = (typ, dims, data_start + off)
    return out


def _gguf_read(path: Path, name: str,
               index: dict | None = None) -> np.ndarray:
    """Read + dequantize a GGUF tensor (Q8_0/F32/F16/BF16).  Returns float32
    ndarray shaped (dims[1], dims[0]) — GGUF dims are innermost-first, so this
    lands directly in torch Linear [out, in] layout."""
    index = index or _gguf_scan(Path(path))
    typ, dims, off = index[name]
    n_elem = 1
    for d in dims:
        n_elem *= d
    with open(path, "rb") as f:
        f.seek(off)
        if typ == 8:                                    # Q8_0
            nb = n_elem // 32
            raw = np.frombuffer(f.read(nb * 34), dtype=np.uint8)
            d = raw.reshape(nb, 34)[:, :2].copy().view(
                np.float16).reshape(nb).astype(np.float32)
            q = raw.reshape(nb, 34)[:, 2:].view(np.int8)
            w = q.astype(np.float32) * d[:, None]
        elif typ in (0, 1, 30):                         # F32/F16/BF16
            fmt, _e, _b = _GGML_TYPE_SIZES[typ]
            raw = np.frombuffer(f.read(n_elem * np.dtype(fmt).itemsize),
                                dtype=fmt)
            w = raw.astype(np.float32)
            if typ == 30:                               # bf16 -> f32
                w = (raw.astype(np.uint32) << 16).view(np.float32)
        else:
            raise ValueError(f"{name}: unsupported ggml type {typ}")
    return w.reshape(dims[::-1])


def _find_gguf_shards(gguf: str | Path) -> list[Path]:
    """Accept a .gguf file or a directory of shards."""
    p = Path(gguf)
    if p.is_dir():
        shards = sorted(p.glob("*.gguf"))
        if not shards:
            raise FileNotFoundError(f"no .gguf files in {p}")
        return shards
    return [p]


def _load_native_mtp(path: str | Path) -> dict[str, dict]:
    """Load the native target MTP block -> {name: {w, source_file, sha256, ...}}.

    The UD-Q4_K_XL GGUF used for target_init contains no mtp.* tensors; the
    native MTP block lives in the BF16 checkpoint.  Accepted layouts:

      * a directory with mtp-manifest.json + raw little-endian .bin files
        (the XeStrata-data extract layout; sha256 of every blob verified), or
      * a .safetensors file containing mtp.* tensors.
    """
    p = Path(path)
    if p.is_file():
        tensors, _meta = load_safetensors(p)
        return {name: {"w": t.float().numpy(), "source_file": str(p),
                       "source_tensor": name, "source_dtype": str(t.dtype),
                       "sha256": hashlib.sha256(_tensor_le_bytes(t)).hexdigest()}
                for name, t in tensors.items() if name.startswith("mtp.")}
    manifest_path = p / "mtp-manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"{p}: expected a .safetensors file or a dir with mtp-manifest.json")
    out = {}
    for e in json.loads(manifest_path.read_text()):
        name = e["name"]
        blob_path = p / e["file"]
        blob = blob_path.read_bytes()
        digest = hashlib.sha256(blob).hexdigest()
        if digest != e["sha256"]:
            raise ValueError(f"{name}: sha256 mismatch in {blob_path}")
        dt = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32}[e["dtype"]]
        arr = np.frombuffer(blob, dtype=np.dtype("<u2" if dt is np.uint16 else dt))
        w = ((arr.astype(np.uint32) << 16).view(np.float32) if e["dtype"] == "BF16"
             else arr.astype(np.float32)).reshape(e["shape"])
        out[name] = {"w": w, "source_file": str(blob_path),
                     "source_tensor": name, "source_shard": e.get("shard"),
                     "source_dtype": e["dtype"], "sha256": digest}
    return out


def hybrid_init(model: DFly2StudentProto, cfg: DFly2ProtoConfig,
                gguf: str | Path, dflash2: str | Path,
                quiet: bool = False, dflash2_layers=(0, 2, 4),
                mtp: str | Path | None = None) -> list[dict]:
    """Warm-start trainable tensors from the target QSA weights (attention),
    the DFlash2 drafter (MLP + layer norms + tap fc) and — optionally — the
    native target MTP block (mtp_fusion).  Returns the init-report entries
    for every tensor touched or deliberately skipped."""
    report = []

    # Target tensors are produced by uka's host dequantizer.
    target, provenance = load_safetensors(Path(gguf))
    if provenance.get("format") != "dfly2_target_init_v1":
        raise ValueError("target init file lacks host-export provenance")

    def gget(name):
        tensor = target[name]
        meta = json.loads(provenance[name])
        layer = int(name.split(".")[1])
        if (meta.get("source_tensor") != name or meta.get("source_layer") != layer or
                not meta.get("source_file") or not meta.get("source_quant_type") or
                meta.get("sha256") != hashlib.sha256(_tensor_le_bytes(tensor)).hexdigest()):
            raise ValueError(f"target init provenance/hash mismatch: {name}")
        return tensor.float().numpy()

    def copy_(dst: torch.Tensor, src: np.ndarray, dst_name: str,
              src_name: str):
        if tuple(src.shape) != tuple(dst.shape):
            raise RuntimeError(
                f"hybrid-init shape mismatch: {dst_name} {list(dst.shape)} "
                f"!= {src_name} {list(src.shape)}")
        with torch.no_grad():
            dst.copy_(torch.from_numpy(np.ascontiguousarray(src)))
        source_tensor = target.get(src_name)
        if source_tensor is not None:
            source_file = str(gguf)
            source_provenance = json.loads(provenance[src_name])
        else:
            source_tensor = tensors[src_name]
            source_file = str(dpath)
            source_provenance = {}
        report.append({"destination": dst_name, "source_file": source_file,
                       "source_tensor": src_name, "shape": list(src.shape),
                       "dtype": str(source_tensor.dtype),
                       "sha256": hashlib.sha256(_tensor_le_bytes(source_tensor)).hexdigest(),
                       "provenance": source_provenance})

    for i, L in enumerate(cfg.paired_qsa_layers):
        attn = model.layers[i].attn
        copy_(attn.q_proj.weight, gget(f"blk.{L}.attn_q.weight"),
              f"layers.{i}.attn.q_proj.weight", f"blk.{L}.attn_q.weight")
        copy_(attn.k_proj.weight, gget(f"blk.{L}.attn_k.weight"),
              f"layers.{i}.attn.k_proj.weight", f"blk.{L}.attn_k.weight")
        copy_(attn.v_proj.weight, gget(f"blk.{L}.attn_v.weight"),
              f"layers.{i}.attn.v_proj.weight", f"blk.{L}.attn_v.weight")
        copy_(attn.o_proj.weight, gget(f"blk.{L}.attn_output.weight"),
              f"layers.{i}.attn.o_proj.weight", f"blk.{L}.attn_output.weight")
        copy_(attn.q_norm.weight, gget(f"blk.{L}.attn_q_norm.weight"),
              f"layers.{i}.attn.q_norm.weight", f"blk.{L}.attn_q_norm.weight")
        copy_(attn.k_norm.weight, gget(f"blk.{L}.attn_k_norm.weight"),
              f"layers.{i}.attn.k_norm.weight", f"blk.{L}.attn_k_norm.weight")

    # ---- source 2: DFlash2 drafter (MLP + layer norms + tap fc)
    dpath = Path(dflash2)
    if dpath.is_dir():
        dpath = dpath / "model.safetensors"
    tensors, _meta = load_safetensors(dpath)
    if len(dflash2_layers) != len(cfg.paired_qsa_layers) or any(j < 0 for j in dflash2_layers):
        raise ValueError("--init-dflash2-layers must have one nonnegative index per student layer")
    for i, j in enumerate(dflash2_layers):
        lay = model.layers[i]
        for sname, dname in (("mlp.gate_proj", "mlp.gate_proj"),
                             ("mlp.up_proj", "mlp.up_proj"),
                             ("mlp.down_proj", "mlp.down_proj"),
                             ("input_norm", "input_layernorm"),
                             ("post_norm", "post_attention_layernorm")):
            src = tensors[f"layers.{j}.{dname}.weight"].float().numpy()
            if sname.startswith("mlp."):
                dst = getattr(lay.mlp, sname.split(".")[-1]).weight
            else:
                dst = getattr(lay, sname).weight
            copy_(dst, src, f"layers.{i}.{sname}.weight",
                  f"layers.{j}.{dname}.weight")
    copy_(model.final_norm.weight, tensors["norm.weight"].float().numpy(),
          "final_norm.weight", "norm.weight")
    if cfg.use_tap_fc:
        copy_(model.fc.weight,
              tensors["fc.weight"].float().numpy(), "fc.weight", "fc.weight")
        copy_(model.hidden_norm.weight,
              tensors["hidden_norm.weight"].float().numpy(),
              "hidden_norm.weight", "hidden_norm.weight")

    # ---- source 3 (optional): native target MTP block -> mtp_fusion
    # Native MTP (src/mtp.cpp): R[s] = fc_hidden(norm4H(R_in)[s]) +
    # fc_embedding(normH(emb)), so enorm (H-dim norm) and
    # eh_proj = [fc_embedding | fc_hidden] transfer exactly; hnorm does not —
    # the native norm spans the 4*H hyper-connection state, not one hidden.
    if mtp is not None:
        mt = _load_native_mtp(mtp)
        fusion = model.mtp_fusion

        def mcopy(dst: torch.Tensor, w: np.ndarray, dst_name: str,
                  srcs: list[dict], note: str | None = None):
            if tuple(w.shape) != tuple(dst.shape):
                raise RuntimeError(
                    f"hybrid-init shape mismatch: {dst_name} {list(dst.shape)} "
                    f"!= {w.shape} from {mtp}")
            with torch.no_grad():
                dst.copy_(torch.from_numpy(np.ascontiguousarray(w)))
            entry = {"destination": dst_name,
                     "source_file": srcs[0]["source_file"],
                     "source_tensor": "+".join(s["source_tensor"] for s in srcs),
                     "shape": list(w.shape),
                     "dtype": srcs[0].get("source_dtype", str(srcs[0]["w"].dtype)),
                     "sha256": hashlib.sha256(
                         np.ascontiguousarray(w).astype("<f4").tobytes()).hexdigest(),
                     "provenance": {"sources": [
                         {k: s[k] for k in ("source_file", "source_tensor",
                                            "source_shard", "sha256") if k in s}
                         for s in srcs]}}
            if note:
                entry["note"] = note
            report.append(entry)

        en = mt.get("mtp.pre_fc_norm_embedding.weight")
        if en is None:
            raise ValueError(f"{mtp}: missing mtp.pre_fc_norm_embedding.weight")
        mcopy(fusion.enorm.weight, en["w"], "mtp_fusion.enorm.weight", [en])
        fe, fh = (mt.get("mtp.fc_embedding.weight"), mt.get("mtp.fc_hidden.weight"))
        if fe is None or fh is None:
            raise ValueError(f"{mtp}: missing mtp.fc_embedding/fc_hidden.weight")
        mcopy(fusion.eh_proj.weight,
              np.concatenate([fe["w"], fh["w"]], axis=1),
              "mtp_fusion.eh_proj.weight", [fe, fh],
              "concat [fc_embedding | fc_hidden]: eh_proj([enorm(e)|hnorm(h)]) "
              "= fc_emb(enorm(e)) + fc_hid(hnorm(h))")
        hn = mt.get("mtp.pre_fc_norm_hidden.weight")
        if hn is not None and tuple(hn["w"].shape) == tuple(fusion.hnorm.weight.shape):
            mcopy(fusion.hnorm.weight, hn["w"], "mtp_fusion.hnorm.weight", [hn])
        else:
            report.append({
                "destination": "mtp_fusion.hnorm.weight",
                "source": "default_initialization",
                "shape": list(fusion.hnorm.weight.shape),
                "dtype": str(fusion.hnorm.weight.dtype),
                "trainable": True,
                "note": "native mtp.pre_fc_norm_hidden.weight "
                        f"{None if hn is None else list(hn['w'].shape)} norms the "
                        "4*H hyper-connection state; student hnorm is H-dim — "
                        "not copied"})
    if not quiet:
        print(f"hybrid-init: {len(report)} tensors "
              f"(attn<-QSA{list(cfg.paired_qsa_layers)}, mlp+norms<-dflash2)")
    return report


def _native_mtp_summary(init_report: list[dict], args) -> str:
    copied = [e["destination"] for e in init_report
              if e["destination"].startswith("mtp_fusion.") and "source_file" in e]
    if copied:
        hnorm = ("hnorm imported" if "mtp_fusion.hnorm.weight" in copied
                 else "hnorm kept default (native norm spans the 4*H "
                      "hyper-connection state)")
        return ("imported " + ", ".join(sorted(copied)) +
                f"; {hnorm}; gate zero-init")
    if getattr(args, "init_mtp", None):
        return "no mtp_fusion tensors imported (shape mismatch)"
    return "not imported: target GGUF has no mtp.* tensors; pass --init-mtp"


# --------------------------------------------------------------------------- #
# JSON-safe RNG state (CPU / numpy / python only -- GPU RNG is re-derived)
# --------------------------------------------------------------------------- #


def _rng_state_json() -> dict:
    nst = np.random.get_state()
    pst = random.getstate()
    return {
        "torch_cpu_b64": base64.b64encode(
            torch.get_rng_state().numpy().tobytes()).decode(),
        "numpy": {"algo": nst[0], "key": nst[1].tolist(), "pos": int(nst[2]),
                  "has_gauss": int(nst[3]), "cached_gauss": float(nst[4])},
        "python": {"version": pst[0], "state": list(pst[1]),
                   "gauss": pst[2]},
    }


def _restore_rng_state(d: dict) -> None:
    torch.set_rng_state(torch.frombuffer(
        bytearray(base64.b64decode(d["torch_cpu_b64"])), dtype=torch.uint8))
    n = d["numpy"]
    np.random.set_state((n["algo"], np.array(n["key"], dtype=np.uint32),
                         int(n["pos"]), int(n["has_gauss"]),
                         float(n["cached_gauss"])))
    p = d["python"]
    random.setstate((int(p["version"]), tuple(p["state"]), p["gauss"]))


def derive_gpu_seed(base_seed: int, step: int) -> int:
    """Deterministic GPU seed from (base_seed, step) -- portable across
    CUDA <-> ROCm because it never touches serialized device RNG state."""
    h = hashlib.sha256(f"dfly2-gpu-rng:{base_seed}:{step}".encode()).digest()
    return int.from_bytes(h[:8], "little") % (2**63 - 1)


def seed_gpu_rng(device: torch.device, base_seed: int, step: int) -> None:
    if device.type == "cuda":
        torch.cuda.manual_seed_all(derive_gpu_seed(base_seed, step))


# --------------------------------------------------------------------------- #
# Immutable generation checkpoints (no pickle, never overwrite)
# --------------------------------------------------------------------------- #

_GEN_RE = re.compile(r"gen_(\d{6})_step(\d{6})$")
GEN_FILES = ("model.safetensors", "optim.safetensors", "state.json")


def _gen_dirs(save_dir: Path) -> list[tuple[int, Path]]:
    """All generation dirs, newest sequence number first."""
    out = []
    if save_dir.is_dir():
        for p in save_dir.iterdir():
            m = _GEN_RE.match(p.name)
            if m and p.is_dir():
                out.append((int(m.group(1)), p))
    return sorted(out, key=lambda t: -t[0])


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _optimizer_state(opt) -> tuple[dict[str, torch.Tensor], dict]:
    """Split optimizer state_dict into (tensors for safetensors, JSON meta)."""
    sd = opt.state_dict()
    tensors, meta_state = {}, {}
    for pidx, fields in sd["state"].items():
        extra = {}
        for k, v in fields.items():
            if torch.is_tensor(v):
                tensors[f"{pidx}.{k}"] = v
            else:
                extra[k] = v
        if extra:
            meta_state[str(pidx)] = extra
    groups = []
    for g in sd["param_groups"]:
        groups.append({k: (list(v) if isinstance(v, tuple) else v)
                       for k, v in g.items()})
    return tensors, {"param_groups": groups, "meta_state": meta_state}


def _rebuild_optimizer_state(tensors: dict[str, torch.Tensor],
                             meta: dict) -> dict:
    state: dict[int, dict] = {}
    for key, t in tensors.items():
        pidx, _, field = key.partition(".")
        state.setdefault(int(pidx), {})[field] = t
    for pidx, extra in meta.get("meta_state", {}).items():
        state.setdefault(int(pidx), {}).update(extra)
    return {"state": state, "param_groups": meta["param_groups"]}


def save_generation(save_dir: Path, model, opt, sched, state: dict, cfg,
                    args, scaler=None) -> Path:
    """Write a new immutable generation dir; existing gens are never touched."""
    seqs = [s for s, _ in _gen_dirs(save_dir)]
    seq = (max(seqs) + 1) if seqs else 1
    gdir = save_dir / f"gen_{seq:06d}_step{state['step']:06d}"
    gdir.mkdir(parents=True, exist_ok=False)

    save_safetensors(dict(model.state_dict()), gdir / "model.safetensors")
    if getattr(args, "no_optim_save", False):
        opt_tensors, opt_meta = {}, {"optim_saved": False}
    else:
        opt_tensors, opt_meta = _optimizer_state(opt)
    save_safetensors(opt_tensors, gdir / "optim.safetensors")

    sjson = {
        "format": "dfly2-gen", "version": 1,
        "step": state["step"], "tokens": state["tokens"],
        "epoch": state["epoch"], "cursor": state["cursor"],
        "device": state["device"], "base_seed": args.seed,
        "config": asdict(cfg), "args": {k: v for k, v in vars(args).items()
                                        if isinstance(v, (int, float, str,
                                                          bool, type(None)))},
        "sched": sched.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "opt_meta": opt_meta,
        "rng": _rng_state_json(),
    }
    (gdir / "state.json").write_text(json.dumps(sjson) + "\n")

    manifest = {"format": "dfly2-gen", "version": 1, "seq": seq,
                "step": state["step"],
                "optim_saved": bool(opt_tensors), "files": {}}
    for name in GEN_FILES:
        p = gdir / name
        manifest["files"][name] = {"size": p.stat().st_size,
                                   "sha256": _sha256(p)}
    (gdir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return gdir


def verify_generation(gdir: Path) -> bool:
    """A generation is valid iff its manifest exists and every listed file
    matches size + SHA-256."""
    mpath = gdir / "manifest.json"
    try:
        manifest = json.loads(mpath.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    files = manifest.get("files", {})
    if sorted(files) != sorted(GEN_FILES):
        return False
    for name, e in files.items():
        p = gdir / name
        try:
            if p.stat().st_size != e["size"] or _sha256(p) != e["sha256"]:
                return False
        except (OSError, KeyError):
            return False
    return True


def load_generation(gdir: Path) -> dict:
    tensors, _ = load_safetensors(gdir / "model.safetensors")
    opt_tensors, _ = load_safetensors(gdir / "optim.safetensors")
    if not opt_tensors:
        raise RuntimeError(
            f"{gdir}: no optimizer state (saved with --no-optim-save); "
            "this generation cannot resume")
    sjson = json.loads((gdir / "state.json").read_text())
    return {"model": tensors, "opt_tensors": opt_tensors,
            "state": sjson}


def find_resume_generation(save_dir: Path, resume_path: str | None) -> Path:
    """Newest SHA-256-verified generation (explicit dir via resume_path)."""
    if resume_path:
        gdir = Path(resume_path)
        if not gdir.is_dir() or not verify_generation(gdir):
            raise RuntimeError(f"resume generation invalid or corrupt: {gdir}")
        return gdir
    for _, gdir in _gen_dirs(save_dir):
        if verify_generation(gdir):
            return gdir
    raise RuntimeError(f"no valid generation under {save_dir}")


# --------------------------------------------------------------------------- #
# Micro-batch planning (constant global batch)
# --------------------------------------------------------------------------- #


def micro_plan(global_batch: int, micro: int) -> list[int]:
    """Chunk sizes whose sum is exactly `global_batch` (last may be partial).

    grad_accum == len(plan) == ceil(global / micro).
    """
    micro = max(1, min(micro, global_batch))
    accum = -(-global_batch // micro)
    plan = [micro] * accum
    plan[-1] = global_batch - micro * (accum - 1)
    return plan


def grad_accum_for(global_batch: int, micro: int) -> int:
    return len(micro_plan(global_batch, micro))


def vram_free_bytes(device: torch.device) -> int:
    """Free VRAM in bytes.  0 on non-CUDA (hook point for tests: monkeypatch)."""
    if device.type == "cuda":
        return int(torch.cuda.mem_get_info(device)[0])
    return 0


def measure_bytes_per_sample(probe_fn, device: torch.device) -> int:
    """Marginal activation bytes for one sample fwd+bwd, measured once with
    CUDA peak stats (pre-measured probe; never relies on OOM).  probe_fn runs
    exactly one micro-batch worth of forward+backward."""
    if device.type != "cuda":
        return 0
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    base = torch.cuda.memory_allocated(device)
    probe_fn()
    torch.cuda.synchronize(device)
    return max(0, int(torch.cuda.max_memory_allocated(device)) - base)


def compute_micro_batch(free_bytes: int, bytes_per_sample: int,
                        global_batch: int, target_frac: float,
                        max_micro: int) -> int:
    """Pre-probe sizing: largest micro-batch whose estimated footprint stays
    within target_frac of the measured free VRAM (pure function for tests)."""
    cap = max(1, min(max_micro, global_batch))
    if free_bytes <= 0 or bytes_per_sample <= 0:
        return cap
    budget = int(free_bytes * target_frac)
    return max(1, min(cap, budget // bytes_per_sample))


# --------------------------------------------------------------------------- #
# Trainer
# --------------------------------------------------------------------------- #

_PREEMPT = False


def _sigusr1(_signum, _frame):
    global _PREEMPT
    _PREEMPT = True


def _install_sigusr1() -> None:
    global _PREEMPT
    _PREEMPT = False
    try:
        signal.signal(signal.SIGUSR1, _sigusr1)
    except (ValueError, AttributeError, OSError):
        pass                                   # non-main-thread / non-POSIX


def _order(n: int, seed: int, epoch: int) -> list[int]:
    g = torch.Generator().manual_seed(seed + epoch * 0x9E3779B1)
    return torch.randperm(n, generator=g).tolist()


def _param_groups(model: torch.nn.Module, weight_decay: float):
    decay, no_decay = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0}]


def make_scheduler(opt, warmup: int, total: int, min_ratio: float = 0.1):
    def fn(step: int) -> float:
        if step < warmup:
            return step / max(1, warmup)
        p = min(1.0, (step - warmup) / max(1, total - warmup))
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * p))
    return torch.optim.lr_scheduler.LambdaLR(opt, fn)


def _forward(model, s, args, use_autocast, autocast_dev, amp_dtype):
    with torch.autocast(autocast_dev, dtype=amp_dtype, enabled=use_autocast):
        return model.forward_batch(
            s["input_ids"], s["positions"], s["ctx_kv"], s["ctx_masks"],
            anchor_hidden=s["anchor_hidden"], taps=s["taps"],
            checkpoint=args.grad_checkpoint)


def evaluate(model, ds, anchor_ids: list[int], args, device,
             batch: int = 8) -> dict:
    """Held-out eval over `anchor_ids` with the active loss + weighting."""
    model.eval()
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(args.dtype)
    use_autocast = amp_dtype is not None and (
        device.type == "cuda" or args.dtype == "bf16")
    autocast_dev = "cuda" if device.type == "cuda" else "cpu"
    C = ds.C
    loss_sum = 0.0
    t1_sum = np.zeros(C)
    t5_sum = np.zeros(C)
    accepted_sum = 0.0
    n = 0
    with torch.no_grad():
        for off in range(0, len(anchor_ids), batch):
            ids = anchor_ids[off:off + batch]
            s = ds.sample_batch(ids, device)
            logits, _ = _forward(model, s, args, use_autocast,
                                 autocast_dev, amp_dtype)
            _, _, rows = batch_loss_terms(logits, s, args, device,
                                          model.cfg.lk_eta)
            loss_sum += float(rows.sum())
            t1, t5 = slot_agreement(logits, s["t_ids"])
            accepted_sum += accepted_prefix_sum(logits, s["t_ids"])
            t1_sum += t1.cpu().numpy()
            t5_sum += t5.cpu().numpy()
            n += len(ids)
    model.train()
    return {"loss": loss_sum / max(1, n),
            "top1": (t1_sum / max(1, n)).tolist(),
            "top5": (t5_sum / max(1, n)).tolist(), "n": n,
            "accepted_length_proxy": 1.0 + accepted_sum / max(1, n)}


def train(args, quiet: bool = False) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)
    _install_sigusr1()

    if args.pos_weighting == "dpace" and args.loss == "lk":
        raise RuntimeError(
            "--pos-weighting dpace is defined only for --loss ce (D-PACE, "
            "arXiv:2605.18810 Sec. 3) and --loss kl (D-PAKL, App. E); the "
            "'lk' blend has no paper-defined adaptive weighting — use "
            "--pos-weighting pos_decay or none")

    reader = Dfly2ShardReader(args.export_dir)

    # ---- pinned teacher config: assert export matched deployment
    # (student reads teacher KV/logits; EXL3/kv-int8/QSA/sampling drift
    # teaches the wrong distribution)
    teacher = check_teacher_meta(args.export_dir, args.expect_teacher,
                                 args.require_teacher_meta, quiet)
    if (args.anchor_region == "generated" and teacher is not None
            and not teacher.get("gen_tokens", 0)):
        raise RuntimeError(
            "--anchor-region generated but the export pinned "
            "gen_tokens=0 (prefill-only): there is no generated region to "
            "supervise; re-export with --gen-tokens > 0")
    if args.val_export_dir:
        check_teacher_meta(args.val_export_dir, args.expect_teacher,
                           args.require_teacher_meta, quiet,
                           label="val-export")

    cfg = build_config(reader, args)
    model = DFly2StudentProto(cfg).to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # ---- warm-start (design §2.3): opt-in hybrid init; a later --resume
    # state_dict load simply overwrites it
    init_report = []
    if args.init == "hybrid":
        gguf_src = args.init_target or str(Path(args.export_dir) / "target_init.safetensors")
        if not Path(gguf_src).is_file():
            raise RuntimeError(
                "--init hybrid needs --init-target or export-dir/target_init.safetensors")
        if not args.init_dflash2:
            raise RuntimeError(
                "--init hybrid needs --init-dflash2 (DFlash2 drafter dir "
                "or model.safetensors)")
        try:
            layers = tuple(int(x) for x in args.init_dflash2_layers.split(","))
        except ValueError as e:
            raise ValueError("--init-dflash2-layers must be comma-separated integers") from e
        init_report = hybrid_init(model, cfg, gguf_src, args.init_dflash2,
                                  quiet, layers, args.init_mtp)
    elif args.init_mtp:
        raise ValueError("--init-mtp requires --init hybrid")

    # ---- anchor region: generated-only uses per-doc prompt boundaries
    # logged by the export session (corpus_export_log.jsonl).  Built before
    # the head check so verify_head can restrict itself to records that will
    # actually be supervised.
    prompt_lens = None
    ds = AnchorDataset(reader, cfg.num_candidates, cfg.mask_token_id,
                       ctx_local=args.ctx_local, max_ctx=args.max_ctx)
    if args.anchor_region == "generated":
        prompt_lens = load_doc_prompt_lens(args.export_dir, ds.docs)
        if not any(pl is not None for pl in prompt_lens):
            raise RuntimeError(
                "--anchor-region generated needs "
                "corpus_export_log.jsonl with prompt_tokens per doc "
                "(produced by dfly2_export_session.py / pipeline serve mode)")
        ds = AnchorDataset(reader, cfg.num_candidates, cfg.mask_token_id,
                           ctx_local=args.ctx_local, max_ctx=args.max_ctx,
                           prompt_lens=prompt_lens)
    if len(ds) == 0:
        raise RuntimeError("no trainable anchors in export dir"
                           + (" after --anchor-region generated filtering"
                              if args.anchor_region == "generated" else ""))

    # ---- shared frozen head: required unless test-only --allow-random-head
    head_path = resolve_head_path(args)
    if head_path is None or not head_path.exists():
        if not args.allow_random_head:
            raise RuntimeError(
                "no shared head found (--shared-head or "
                f"{args.export_dir}/shared_head.safetensors). Refusing to "
                "train with randomly-initialized frozen embed/lm_head; pass "
                "--allow-random-head to override (test-only).")
        if not args.tiny:
            raise RuntimeError(
                "--allow-random-head is only valid together with --tiny "
                "(production runs require a verified shared head).")
        if not quiet:
            print("[warn] --allow-random-head: embed/lm_head stay random "
                  "(test-only path)")
    else:
        load_shared_head(model, head_path)
        # verify on records that are actually supervised: with
        # --anchor-region generated that is the generated region of each
        # doc (position >= prompt boundary); otherwise the first records.
        chk_ids = None
        if args.anchor_region == "generated":
            chk_ids = []
            for (d0, d1), pl in zip(ds.docs, prompt_lens):
                if pl is not None:
                    chk_ids += list(range(d0 + pl, d1))
        chk = verify_head(model, reader, args.head_check_samples,
                          args.head_check_tol, args.head_check_min_top1,
                          rec_ids=chk_ids)
        if not chk["ok"]:
            raise RuntimeError(
                f"shared head verify-on-load FAILED: {chk} -- the loaded "
                "lm_head does not reproduce the exported teacher top-K; "
                "aborting before any training step")
        if not quiet:
            print(f"head={head_path} verify: top1={chk['top1_match']:.2f} "
                  f"mean_abs_err={chk['mean_abs_err']:.4f} "
                  f"max_abs_err={chk['max_abs_err']:.4f} "
                  f"zero_logit={chk['zero_logit']} n={chk['checked']}")

    # ---- held-out validation: separate eval export wins over --val-frac
    val_ds = None
    val_ids: list[int] = []
    if args.val_export_dir:
        vreader = Dfly2ShardReader(args.val_export_dir)
        val_ds = AnchorDataset(vreader, cfg.num_candidates, cfg.mask_token_id,
                               ctx_local=args.ctx_local, max_ctx=args.max_ctx)
        if args.anchor_region == "generated":
            vplens = load_doc_prompt_lens(args.val_export_dir, val_ds.docs)
            val_ds = AnchorDataset(vreader, cfg.num_candidates,
                                   cfg.mask_token_id, ctx_local=args.ctx_local,
                                   max_ctx=args.max_ctx, prompt_lens=vplens)
        if len(val_ds) == 0:
            raise RuntimeError(f"no anchors in --val-export-dir "
                               f"{args.val_export_dir}")
        val_ids = list(range(len(val_ds)))[:args.val_samples]
        train_ids = list(range(len(ds)))
        val_source = f"eval-export {args.val_export_dir}"
    else:
        # ---- document-level held-out split (deterministic by seed)
        train_ids = list(range(len(ds)))
        n_docs = len(ds.docs)
        n_val_docs = (max(1, int(round(args.val_frac * n_docs)))
                      if args.val_frac > 0 and n_docs > 1 else 0)
        val_source = f"held-out {n_val_docs}/{n_docs} docs"
        if n_val_docs:
            g = torch.Generator().manual_seed(args.seed ^ 0x5EED)
            perm = torch.randperm(n_docs, generator=g).tolist()
            val_docs = set(perm[:n_val_docs])
            val_ids = [k for k in range(len(ds))
                       if int(ds.anchor_doc[k]) in val_docs]
            train_ids = [k for k in range(len(ds))
                         if int(ds.anchor_doc[k]) not in val_docs]
            val_ids = val_ids[:args.val_samples]
            if not train_ids:
                raise RuntimeError("--val-frac left no training documents")
    if not quiet:
        print(f"export={args.export_dir} records={len(reader)} "
              f"anchors={len(train_ids)}(+{len(val_ids)} val) "
              f"docs={len(ds.docs)} region={args.anchor_region} "
              f"val={val_source} "
              f"trainable={n_train/1e6:.1f}M "
              f"H={cfg.hidden_size} L={cfg.num_layers} kv={cfg.num_kv_heads}x{cfg.head_dim}")

    # ---- global batch: exact supervised anchors per optimizer step
    global_batch = (args.global_batch_size
                    or args.batch_size * args.grad_accum)
    micro = max(1, args.batch_size)
    plan = micro_plan(global_batch, micro)
    # token accounting counts *supervised* tokens only (C of C+1 block rows)
    tok_per_step = global_batch * cfg.num_candidates

    max_tokens = STAGE_TOKENS.get(args.stage, args.max_tokens)
    if max_tokens is None:
        raise ValueError("--stage custom requires --max-tokens")
    total_steps = math.ceil(max_tokens / tok_per_step)
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)

    opt = torch.optim.AdamW(_param_groups(model, args.weight_decay),
                            lr=args.lr, betas=(0.9, 0.95), eps=1e-8)
    sched = make_scheduler(opt, min(args.warmup, max(1, total_steps - 1)),
                           max(1, total_steps))
    state = {"step": 0, "tokens": 0, "epoch": 0, "cursor": 0,
             "device": str(device)}

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    if not args.resume:
        mapped = {entry["destination"] for entry in init_report}
        for name, param in model.named_parameters():
            if name in mapped:
                continue
            if head_path and name in ("embed.weight", "lm_head.weight"):
                source = "embed_tokens.weight" if name == "embed.weight" else "lm_head.weight"
                init_report.append({"destination": name, "source_file": str(head_path),
                                    "source_tensor": source, "shape": list(param.shape),
                                    "dtype": str(param.dtype),
                                    "destination_sha256": hashlib.sha256(_tensor_le_bytes(param)).hexdigest(),
                                    "frozen": True})
            else:
                kind = "zero" if name in ("mtp_fusion.gate", "correction.down_proj.weight") else "default_initialization"
                init_report.append({"destination": name, "source": kind,
                                    "shape": list(param.shape), "dtype": str(param.dtype),
                                    "trainable": param.requires_grad})
        report_path = save_dir / "init_report.json"
        if report_path.exists():
            raise RuntimeError(f"initialization report already exists: {report_path}")
        report_path.write_text(json.dumps({"init": args.init, "tensors": init_report,
            "dropped_dflash2": (["attention", "attention_conv", "mlp_conv"] if args.init == "hybrid" else []),
            "tap_fusion": "enabled" if cfg.use_tap_fc else "disabled: export has no taps",
            "native_mtp": _native_mtp_summary(init_report, args)}, indent=2) + "\n")

    # ---- AMP: fp16 (and bf16) autocast; GradScaler only on CUDA+fp16
    scaler = None
    if args.dtype == "fp16" and device.type == "cuda":
        scaler = torch.amp.GradScaler("cuda")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(args.dtype)
    use_autocast = amp_dtype is not None and (
        device.type == "cuda" or args.dtype == "bf16")
    autocast_dev = "cuda" if device.type == "cuda" else "cpu"

    if args.resume:
        gdir = find_resume_generation(save_dir, args.resume_path)
        ck = load_generation(gdir)
        want = {k: asdict(cfg)[k] for k in
                ("hidden_size", "num_layers", "num_q_heads", "num_kv_heads",
                 "head_dim", "vocab_size", "num_candidates")}
        have = {k: ck["state"]["config"][k] for k in want}
        if want != have:
            raise RuntimeError(f"checkpoint config mismatch: {have} != {want}")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(_rebuild_optimizer_state(
            ck["opt_tensors"], ck["state"]["opt_meta"]))
        sched.load_state_dict(ck["state"]["sched"])
        state.update({k: ck["state"][k] for k in
                      ("step", "tokens", "epoch", "cursor")})
        if ck["state"].get("scaler") is not None and scaler is not None:
            scaler.load_state_dict(ck["state"]["scaler"])
        _restore_rng_state(ck["state"]["rng"])
        # GPU RNG: derived deterministically from (base_seed, step); identical
        # on CUDA and ROCm because nothing device-specific is serialized.
        seed_gpu_rng(device, ck["state"]["base_seed"], state["step"])
        if not quiet:
            print(f"resumed {gdir}: step={state['step']} tokens={state['tokens']}")
    else:
        seed_gpu_rng(device, args.seed, 0)

    order = _order(len(train_ids), args.seed, state["epoch"])
    # ---- pre-measured auto micro-batch sizing (preferred over OOM retry)
    if args.auto_microbatch and device.type == "cuda":
        def _probe():
            s = ds.sample_batch([train_ids[order[state["cursor"]
                                               % len(order)]]], device)
            logits, _ = _forward(model, s, args, use_autocast,
                                 autocast_dev, amp_dtype)
            _, _, rows = batch_loss_terms(logits, s, args, device,
                                          cfg.lk_eta)
            rows.mean().backward()
            opt.zero_grad(set_to_none=True)

        per_sample = measure_bytes_per_sample(_probe, device)
        new_micro = compute_micro_batch(vram_free_bytes(device), per_sample,
                                        global_batch, args.target_vram_frac,
                                        args.batch_size)
        if new_micro != micro:
            micro = new_micro
            plan = micro_plan(global_batch, micro)
        if not quiet:
            print(f"auto-microbatch: micro={micro} accum={len(plan)} "
                  f"global={global_batch} (probe={per_sample/2**20:.1f} MiB "
                  f"free={vram_free_bytes(device)/2**30:.2f} GiB)")

    metrics_path = save_dir / "metrics.jsonl"
    mlog = open(metrics_path, "a")
    t0 = time.time()
    tok0 = state["tokens"]
    history: list[dict] = []

    def preempted() -> bool:
        return _PREEMPT or (args.stop_file is not None
                            and os.path.exists(args.stop_file))

    def save_gen() -> Path:
        return save_generation(save_dir, model, opt, sched, state, cfg, args,
                               scaler)

    model.train()
    while state["tokens"] < max_tokens and state["step"] < total_steps:
        # optimizer-step boundary: honor preemption requests
        if preempted():
            g = save_gen()
            mlog.close()
            if not quiet:
                print(f"preempted at step {state['step']}: saved {g}; "
                      f"exit {PREEMPT_EXIT}")
            sys.exit(PREEMPT_EXIT)

        # snapshot for OOM fallback retry (samples are cursor-deterministic)
        snap = (state["epoch"], state["cursor"], list(order))
        oom_retries = 0
        while True:
            try:
                opt.zero_grad(set_to_none=True)
                agg_loss = 0.0
                pos_w_sum = torch.zeros(cfg.num_candidates)
                top1_sum = np.zeros(cfg.num_candidates)
                top5_sum = np.zeros(cfg.num_candidates)
                for chunk in plan:
                    ks = []
                    for _ in range(chunk):
                        if state["cursor"] >= len(order):
                            state["epoch"] += 1
                            state["cursor"] = 0
                            order = _order(len(train_ids), args.seed,
                                           state["epoch"])
                            if not quiet:
                                print(f"[epoch {state['epoch']}] anchor order "
                                      f"reshuffled ({len(train_ids)} anchors)")
                        ks.append(train_ids[order[state["cursor"]]])
                        state["cursor"] += 1
                    s = ds.sample_batch(ks, device)
                    logits, _ = _forward(model, s, args, use_autocast,
                                         autocast_dev, amp_dtype)
                    _, w, loss_rows = batch_loss_terms(
                        logits, s, args, device, cfg.lk_eta)
                    loss = loss_rows.sum() / global_batch
                    (scaler.scale(loss) if scaler is not None
                     else loss).backward()
                    agg_loss += float(loss.detach()) * global_batch
                    pos_w_sum += (w.detach().float().cpu().sum(0)
                                  if w.dim() > 1 else w.detach().cpu() * len(ks))
                    t1, t5 = slot_agreement(logits, s["t_ids"])
                    top1_sum += t1.cpu().numpy()
                    top5_sum += t5.cpu().numpy()
                if scaler is not None:
                    scaler.unscale_(opt)
                gn = torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    args.clip)
                if scaler is not None:
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                sched.step()
                break                                   # step done
            except torch.cuda.OutOfMemoryError:         # last-resort net only
                oom_retries += 1
                if oom_retries > 3 or micro <= 1:
                    raise
                micro = max(1, micro // 2)
                plan = micro_plan(global_batch, micro)
                state["epoch"], state["cursor"], order = (
                    snap[0], snap[1], list(snap[2]))
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                if not quiet:
                    print(f"OOM: retry step with micro={micro} "
                          f"accum={len(plan)} (attempt {oom_retries})")

        state["step"] += 1
        state["tokens"] += tok_per_step

        rec = {"step": state["step"], "tokens": state["tokens"],
               "epoch": state["epoch"],
               "loss": round(agg_loss / global_batch, 6),
               "lr": sched.get_last_lr()[0],
               "grad_norm": round(float(gn), 4),
               "sup_tok_s": round((state["tokens"] - tok0) /
                                  max(1e-9, time.time() - t0), 1),
               "pos_weighting": args.pos_weighting,
               "pos_w": [round(x, 6) for x in
                         (pos_w_sum / global_batch).tolist()],
               "micro": micro, "accum": len(plan),
               "global_batch": global_batch,
               "top1": [round(x, 4) for x in (top1_sum / global_batch).tolist()],
               "top5": [round(x, 4) for x in (top5_sum / global_batch).tolist()]}
        history.append(rec)
        if state["step"] % args.log_every == 0 or state["step"] == total_steps:
            if val_ids:
                v = evaluate(model, val_ds or ds, val_ids, args, device,
                             batch=max(1, micro))
                rec["val_loss"] = round(v["loss"], 6)
                rec["val_top1"] = [round(x, 4) for x in v["top1"]]
                rec["val_top5"] = [round(x, 4) for x in v["top5"]]
                rec["val_accepted_length_proxy"] = round(v["accepted_length_proxy"], 6)
            else:
                rec["val_loss"] = rec["val_top1"] = rec["val_top5"] = None
                rec["val_accepted_length_proxy"] = None
            mlog.write(json.dumps(rec) + "\n")
            mlog.flush()
            if not quiet:
                vmsg = (f" val_loss={rec['val_loss']:.4f}"
                        if rec["val_loss"] is not None else "")
                print(f"step {rec['step']}/{total_steps} sup_tok={rec['tokens']} "
                      f"loss={rec['loss']:.4f}{vmsg} "
                      f"gnorm={rec['grad_norm']:.2f} "
                      f"top1={rec['top1']} sup_tok/s={rec['sup_tok_s']}")
        if state["step"] % args.ckpt_every == 0 or state["step"] == total_steps:
            save_gen()

    mlog.close()
    return {"steps": state["step"], "tokens": state["tokens"],
            "metrics": metrics_path, "save_dir": save_dir,
            "history": history}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--export-dir", required=True, help="teacher_export directory")
    p.add_argument("--save-dir", required=True, help="checkpoint + metrics dir")
    p.add_argument("--stage", choices=["s0", "s1", "custom"], default="custom")
    p.add_argument("--max-tokens", type=int, default=None,
                   help="required for --stage custom")
    p.add_argument("--max-steps", type=int, default=None, help="cap optimizer steps")
    p.add_argument("--resume", action="store_true",
                   help="resume newest valid generation under --save-dir")
    p.add_argument("--resume-path", default=None,
                   help="explicit gen_* directory to resume from")
    p.add_argument("--no-optim-save", action="store_true",
                   help="write an empty optim.safetensors in generations "
                   "(smoke runs; such gens cannot --resume)")
    p.add_argument("--ckpt-every", type=int, default=100,
                   help="write a new generation dir every N steps")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=4,
                   help="micro-batch size (anchors per batched forward)")
    p.add_argument("--grad-accum", type=int, default=1,
                   help="chunks per step when --global-batch-size is unset")
    p.add_argument("--global-batch-size", type=int, default=None,
                   help="exact supervised anchors per optimizer step; "
                        "grad_accum is derived as ceil(global/micro)")
    p.add_argument("--auto-microbatch", action="store_true",
                   help="size micro-batch from a pre-measured VRAM probe")
    p.add_argument("--target-vram-frac", type=float, default=0.80,
                   help="free-VRAM fraction the micro-batch may use")
    p.add_argument("--val-frac", type=float, default=0.05,
                   help="fraction of documents held out for validation "
                        "(0 disables)")
    p.add_argument("--val-export-dir", default=None,
                   help="separate teacher-export dir used for validation "
                        "(e.g. corpus_prep eval split); overrides --val-frac")
    p.add_argument("--val-samples", type=int, default=16,
                   help="max held-out anchors scored per eval")
    p.add_argument("--anchor-region", choices=["all", "generated"],
                   default="all",
                   help="generated: keep only anchors in each doc's "
                        "model-generated region (pos >= logged prompt_tokens); "
                        "use for exports produced with --gen-tokens > 0")
    p.add_argument("--expect-teacher", action="append", default=[],
                   metavar="KEY=VALUE",
                   help="assert meta.json['teacher'][KEY] == VALUE "
                        "(dotted keys reach nested dicts, values JSON-parsed: "
                        "kv_int8=true, gen_tokens=256); mismatch aborts. "
                        "Repeatable")
    p.add_argument("--require-teacher-meta", action="store_true",
                   help="abort when meta.json has no pinned 'teacher' "
                        "config (unverified export)")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--dtype", choices=["fp32", "bf16", "fp16"], default="fp32",
                   help="fp16 enables GradScaler on CUDA/ROCm; no-op on CPU")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--tiny", action="store_true",
                   help="shrink q-heads/MLP for CPU smoke tests")
    p.add_argument("--init", choices=["random", "hybrid"], default="random",
                   help="random = Xavier; hybrid = warm-start (design §2.3): "
                   "attn q/k/v/o + q/k norms from the paired target QSA "
                   "layers (host-exported target_init), MLP + layer norms + tap fc from the "
                   "DFlash2 drafter.  Opt-in until proven.")
    p.add_argument("--init-target", default=None,
                   help="target_init.safetensors produced by uka-dfly2-target-init")
    p.add_argument("--init-dflash2", default=None,
                   help="DFlash2 drafter dir (with model.safetensors + "
                   "config.json) or the .safetensors file")
    p.add_argument("--init-dflash2-layers", default="0,2,4",
                   help="comma-separated DFlash2 source layer for each student layer")
    p.add_argument("--init-mtp", default=None,
                   help="native target MTP block: dir with mtp-manifest.json + "
                   "raw .bin tensors, or a .safetensors with mtp.* tensors "
                   "(target GGUF shards contain no mtp.* tensors). Copies "
                   "enorm + eh_proj=[fc_embedding|fc_hidden]; hnorm stays "
                   "default (native norm spans 4*H HC state), gate stays 0")
    p.add_argument("--loss", choices=["ce", "kl", "lk"], default="ce")
    p.add_argument("--pos-weighting", choices=["none", "pos_decay", "dpace"],
                   default="none",
                   help="pos_decay = DFlash fixed decay^r schedule; dpace = "
                        "D-PACE adaptive weights (arXiv:2605.18810)")
    p.add_argument("--pos-decay", type=float, default=0.8,
                   help="fixed per-position decay for pos_decay mode "
                        "(1.0 = uniform): slot r weight = decay^r = "
                        "exp(-r/gamma). The paper's B=8 runs used gamma=4 "
                        "(decay ~= 0.78); default 0.8 ~= gamma 4.5")
    p.add_argument("--dpace-alpha", type=float, default=0.5,
                   help="D-PACE asymmetric smoothing alpha (paper default 0.5)")
    p.add_argument("--dpace-normalize", choices=["none", "block"],
                   default="none",
                   help="none = paper Eq. (9) unnormalized sum_j w_j L_j "
                        "(confident blocks carry more total weight); "
                        "block = divide each block by sum(w) "
                        "(older comparison behavior)")
    p.add_argument("--lk-eta", type=float, default=3.0)
    p.add_argument("--num-candidates", type=int, default=5)
    p.add_argument("--ctx-local", type=int, default=None,
                   help="forced local context window in tokens (default: "
                        "shard local_tiles * tile_size, uka parity)")
    p.add_argument("--max-ctx", type=int, default=4096,
                   help="cap on context positions per sample")
    p.add_argument("--block-mode", choices=["causal", "bidirectional"],
                   default="causal")
    p.add_argument("--mask-token-id", type=int, default=248077)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stop-file", default=None,
                   help="if this path exists at an optimizer-step boundary, "
                        "save a generation and exit 85")
    p.add_argument("--shared-head", default=None,
                   help="shared_head.safetensors with embed_tokens.weight and "
                        "lm_head.weight (default: auto-discover inside "
                        "--export-dir)")
    p.add_argument("--allow-random-head", action="store_true",
                   help="test-only (tiny): permit training without a shared head")
    p.add_argument("--head-check-tol", type=float, default=5e-2,
                   help="max abs error between lm_head(final_hidden) and the "
                        "recorded teacher top-K logits")
    p.add_argument("--head-check-samples", type=int, default=16,
                   help="records used for the startup head verification")
    p.add_argument("--head-check-min-top1", type=float, default=0.75,
                   help="minimum top-1 match fraction for head verification")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    out = train(args)
    print(f"done: steps={out['steps']} tokens={out['tokens']} "
          f"save_dir={out['save_dir']} metrics={out['metrics']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
