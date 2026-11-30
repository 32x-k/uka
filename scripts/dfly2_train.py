#!/usr/bin/env python3
"""DFly2 local-distillation training driver (Stage S0/S1 gates).

Reads P1 teacher-export shards via scripts/dfly2_shard_reader.py and trains
the DFly2 student defined in scripts/dfly2_student_proto.py on anchor blocks:

  block = [E(anchor), E(mask) x num_candidates]  (B = 1 + C rows)
  slot r predicts the token at position anchor_pos + r (r = 1..C)
  context = target-indexer sparse tiles UNION a forced local window, all at
            positions <= anchor_pos (structural no-future-leakage, matching
            inference-time visibility exactly)

Losses (--loss):  ce  = per-slot CE
                  kl  = teacher top-K KL (full-vocab student softmax, residual bin)
                  lk  = lam*KL + (1-lam)*TV on the top-K+residual subspace,
                        lam = exp(-eta*(1-TV))  (AngelSpec LK)
--dpace multiplies slot r's loss by decay^r (position-decay weighting).

Checkpoints (--save-dir/checkpoint.pt) store model/optimizer/scheduler/RNG
state plus the dataloader cursor, so --resume continues bit-identically.
Metrics are appended as JSONL to --save-dir/metrics.jsonl.

Example (CPU smoke on synthetic shards):
    python3 scripts/dfly2_train.py --export-dir /tmp/texp --device cpu --tiny \
        --stage s0 --max-steps 20 --save-dir /tmp/ckpt
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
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


# --------------------------------------------------------------------------- #
# Model config derived from the shard header (+ --tiny shrink for CPU tests)
# --------------------------------------------------------------------------- #


def build_config(reader: Dfly2ShardReader, args) -> DFly2ProtoConfig:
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
        dpace_decay=args.dpace_decay,
        lk_eta=args.lk_eta,
    )


# --------------------------------------------------------------------------- #
# Dataset: anchor samples over teacher-export records
# --------------------------------------------------------------------------- #


class AnchorDataset:
    """Indexable view of trainable anchors inside a teacher_export directory.

    A document is a maximal run of records whose position_id increments by 1.
    Anchors are flagged records (anchor_flag) with `num_candidates` following
    records inside the same document; if no record is flagged, positions are
    strided every `block_rows` instead.
    """

    def __init__(self, reader: Dfly2ShardReader, num_candidates: int,
                 mask_token_id: int, ctx_local: int = 64, max_ctx: int = 4096,
                 kv_cache_limit: int = 65536):
        self.reader = reader
        self.C = num_candidates
        self.mask_id = mask_token_id
        self.ctx_local = ctx_local
        self.max_ctx = max_ctx
        self.kv_cache_limit = kv_cache_limit
        self._kv_cache: dict[int, np.ndarray] = {}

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

    def __len__(self) -> int:
        return len(self.anchors)

    def _kv_at(self, j: int) -> np.ndarray:
        kv = self._kv_cache.get(j)
        if kv is None:
            kv = np.asarray(self.reader.record(j)["kv_pairs"], dtype=np.float16)
            if len(self._kv_cache) >= self.kv_cache_limit:
                self._kv_cache.clear()
            self._kv_cache[j] = kv
        return kv

    def sample(self, k: int, device: torch.device | str = "cpu") -> dict:
        r = self.reader
        i = self.anchors[k]
        d0, _ = self.docs[self._doc_of[i]]
        pos0 = int(self.poss[d0])
        anchor_pos = int(self.poss[i])
        rec_i = r.record(i)

        # ---- context positions: union of per-layer expanded sparse tiles
        #      (<= anchor_pos, same doc) + forced local window, all <= anchor.
        sel_pos: list[np.ndarray] = []
        union = set()
        for l in range(r.n_paired):
            p = r.expand_tiles(rec_i["sparse_tiles"][l], anchor_pos)
            p = p[(p >= pos0) & (p <= anchor_pos)]
            sel_pos.append(p)
            union.update(p.tolist())
        lo = max(pos0, anchor_pos - self.ctx_local + 1)
        union.update(range(lo, anchor_pos + 1))
        ctx_positions = np.array(sorted(union), dtype=np.int64)
        if ctx_positions.size > self.max_ctx:
            ctx_positions = ctx_positions[-self.max_ctx:]
        idx_of = {int(p): k for k, p in enumerate(ctx_positions)}
        sel_idx = [
            torch.tensor([idx_of[int(p)] for p in sel_pos[l] if int(p) in idx_of],
                         dtype=torch.long)
            for l in range(r.n_paired)
        ]

        rec_idx = d0 + (ctx_positions - pos0)
        kvs = np.stack([self._kv_at(int(j)) for j in rec_idx])  # [S,P,2,nkv,hd]
        ctx_kv = [
            (torch.from_numpy(np.ascontiguousarray(kvs[:, l, 0]).transpose(1, 0, 2)).float(),
             torch.from_numpy(np.ascontiguousarray(kvs[:, l, 1]).transpose(1, 0, 2)).float())
            for l in range(r.n_paired)
        ]

        C = self.C
        teacher = [r.record(i + o) for o in range(C)]  # slots 1..C <- records i..i+C-1
        sample = {}
        sample["input_ids"] = torch.tensor(
            [int(self.toks[i])] + [self.mask_id] * C, dtype=torch.long)
        sample["positions"] = torch.arange(anchor_pos, anchor_pos + C + 1,
                                           dtype=torch.long)
        sample["ctx_kv"] = ctx_kv
        sample["ctx_pos"] = torch.from_numpy(ctx_positions)
        sample["sel_idx"] = sel_idx
        sample["anchor_hidden"] = torch.from_numpy(
            rec_i["final_hidden"].astype(np.float32))
        sample["taps"] = (torch.from_numpy(rec_i["taps"].astype(np.float32))
                          if r.has_taps else None)
        sample["labels"] = torch.from_numpy(self.toks[i + 1:i + C + 1].copy())
        sample["t_ids"] = torch.from_numpy(
            np.stack([t["topk_ids"].astype(np.int64) for t in teacher]))
        sample["t_logits"] = torch.from_numpy(
            np.stack([t["topk_logits"].astype(np.float32) for t in teacher]))
        sample["t_res"] = torch.tensor(
            [float(t["residual_mass"]) for t in teacher], dtype=torch.float32)
        return self._to_device(sample, device)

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
    """Returns the per-slot loss vector [C].

    logits [C, V] student; t_logits/t_ids [C, K] teacher top-K (raw logits),
    t_res [C] teacher residual mass outside the top-K.
    """
    logits = logits.float()
    if mode == "ce":
        return F.cross_entropy(logits, labels, reduction="none")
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


def slot_agreement(logits: torch.Tensor, t_ids: torch.Tensor) -> tuple[list, list]:
    """Per-slot teacher agreement: argmax == teacher top-1 / in teacher top-5."""
    am = logits.detach().argmax(-1)
    top1 = (am == t_ids[:, 0]).float().tolist()
    top5 = (am.unsqueeze(-1) == t_ids[:, :5]).any(-1).float().tolist()
    return top1, top5


# --------------------------------------------------------------------------- #
# Trainer
# --------------------------------------------------------------------------- #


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


def save_checkpoint(path: Path, model, opt, sched, state: dict, cfg, args) -> None:
    ckpt = {
        "model": model.state_dict(),
        "opt": opt.state_dict(),
        "sched": sched.state_dict(),
        "state": state,
        "config": asdict(cfg),
        "rng": {"torch": torch.get_rng_state(),
                "numpy": np.random.get_state(),
                "python": random.getstate()},
        "args": vars(args),
    }
    if state["device"].startswith("cuda"):
        ckpt["rng"]["cuda"] = torch.cuda.get_rng_state()
    tmp = path.with_suffix(".tmp")
    torch.save(ckpt, tmp)
    os.replace(tmp, path)


def train(args, quiet: bool = False) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)

    reader = Dfly2ShardReader(args.export_dir)
    cfg = build_config(reader, args)
    model = DFly2StudentProto(cfg).to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ds = AnchorDataset(reader, cfg.num_candidates, cfg.mask_token_id,
                       ctx_local=args.ctx_local, max_ctx=args.max_ctx)
    if len(ds) == 0:
        raise RuntimeError("no trainable anchors in export dir")
    if not quiet:
        print(f"export={args.export_dir} records={len(reader)} anchors={len(ds)} "
              f"docs={len(ds.docs)} trainable={n_train/1e6:.1f}M "
              f"H={cfg.hidden_size} L={cfg.num_layers} kv={cfg.num_kv_heads}x{cfg.head_dim}")

    max_tokens = STAGE_TOKENS.get(args.stage, args.max_tokens)
    if max_tokens is None:
        raise ValueError("--stage custom requires --max-tokens")
    per_step = args.batch_size * args.grad_accum
    tok_per_step = per_step * cfg.block_rows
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
    ckpt_path = save_dir / "checkpoint.pt"
    if args.resume:
        src = Path(args.resume_path) if args.resume_path else ckpt_path
        ck = torch.load(src, map_location="cpu", weights_only=False)
        want = {k: asdict(cfg)[k] for k in
                ("hidden_size", "num_layers", "num_q_heads", "num_kv_heads",
                 "head_dim", "vocab_size", "num_candidates")}
        have = {k: ck["config"][k] for k in want}
        if want != have:
            raise RuntimeError(f"checkpoint config mismatch: {have} != {want}")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        state.update({k: ck["state"][k] for k in ("step", "tokens", "epoch", "cursor")})
        torch.set_rng_state(ck["rng"]["torch"])
        np.random.set_state(ck["rng"]["numpy"])
        random.setstate(ck["rng"]["python"])
        if "cuda" in ck["rng"] and device.type == "cuda":
            torch.cuda.set_rng_state(ck["rng"]["cuda"])
        if not quiet:
            print(f"resumed {src}: step={state['step']} tokens={state['tokens']}")

    metrics_path = save_dir / "metrics.jsonl"
    mlog = open(metrics_path, "a")
    order = _order(len(ds), args.seed, state["epoch"])
    use_bf16 = args.dtype == "bf16"
    autocast_dev = "cuda" if device.type == "cuda" else "cpu"
    t0 = time.time()
    tok0 = state["tokens"]
    history: list[dict] = []

    model.train()
    while state["tokens"] < max_tokens and state["step"] < total_steps:
        opt.zero_grad(set_to_none=True)
        agg_loss = 0.0
        top1_sum = np.zeros(cfg.num_candidates)
        top5_sum = np.zeros(cfg.num_candidates)
        for _ in range(per_step):
            if state["cursor"] >= len(order):
                state["epoch"] += 1
                state["cursor"] = 0
                order = _order(len(ds), args.seed, state["epoch"])
            s = ds.sample(order[state["cursor"]], device)
            state["cursor"] += 1
            with torch.autocast(autocast_dev, dtype=torch.bfloat16, enabled=use_bf16):
                logits, _ = model(s["input_ids"], s["positions"], s["ctx_kv"],
                                  s["ctx_pos"], s["sel_idx"],
                                  anchor_hidden=s["anchor_hidden"], taps=s["taps"],
                                  checkpoint=args.grad_checkpoint)
            per = per_slot_loss(args.loss, logits, s["labels"], s["t_logits"],
                                s["t_ids"], s["t_res"], cfg.lk_eta)
            if args.dpace:
                w = cfg.dpace_decay ** torch.arange(cfg.num_candidates,
                                                    device=logits.device,
                                                    dtype=torch.float32)
            else:
                w = torch.ones(cfg.num_candidates, device=logits.device)
            loss = (per * w).sum() / w.sum() / per_step
            loss.backward()
            agg_loss += float(loss.detach()) * per_step
            t1, t5 = slot_agreement(logits, s["t_ids"])
            top1_sum += np.array(t1)
            top5_sum += np.array(t5)

        gn = torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], args.clip)
        opt.step()
        sched.step()
        state["step"] += 1
        state["tokens"] += tok_per_step

        rec = {"step": state["step"], "tokens": state["tokens"],
               "loss": round(agg_loss / per_step, 6),
               "lr": sched.get_last_lr()[0],
               "grad_norm": round(float(gn), 4),
               "tok_s": round((state["tokens"] - tok0) / max(1e-9, time.time() - t0), 1),
               "top1": [round(x, 4) for x in (top1_sum / per_step).tolist()],
               "top5": [round(x, 4) for x in (top5_sum / per_step).tolist()]}
        history.append(rec)
        if state["step"] % args.log_every == 0 or state["step"] == total_steps:
            mlog.write(json.dumps(rec) + "\n")
            mlog.flush()
            if not quiet:
                print(f"step {rec['step']}/{total_steps} tok={rec['tokens']} "
                      f"loss={rec['loss']:.4f} gnorm={rec['grad_norm']:.2f} "
                      f"top1={rec['top1']} tok/s={rec['tok_s']}")
        if state["step"] % args.ckpt_every == 0 or state["step"] == total_steps:
            save_checkpoint(ckpt_path, model, opt, sched, state, cfg, args)
            if state["step"] % args.ckpt_every == 0:
                save_checkpoint(save_dir / f"checkpoint_step{state['step']}.pt",
                                model, opt, sched, state, cfg, args)

    mlog.close()
    return {"steps": state["step"], "tokens": state["tokens"],
            "metrics": metrics_path, "checkpoint": ckpt_path,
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
    p.add_argument("--resume", action="store_true")
    p.add_argument("--resume-path", default=None)
    p.add_argument("--ckpt-every", type=int, default=100)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--tiny", action="store_true",
                   help="shrink q-heads/MLP for CPU smoke tests")
    p.add_argument("--loss", choices=["ce", "kl", "lk"], default="ce")
    p.add_argument("--dpace", action="store_true", help="D-PACE position decay")
    p.add_argument("--dpace-decay", type=float, default=0.8)
    p.add_argument("--lk-eta", type=float, default=3.0)
    p.add_argument("--num-candidates", type=int, default=5)
    p.add_argument("--ctx-local", type=int, default=64,
                   help="forced local context window (tokens)")
    p.add_argument("--max-ctx", type=int, default=4096,
                   help="cap on context positions per sample")
    p.add_argument("--block-mode", choices=["causal", "bidirectional"],
                   default="causal")
    p.add_argument("--mask-token-id", type=int, default=248077)
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    out = train(args)
    print(f"done: steps={out['steps']} tokens={out['tokens']} "
          f"ckpt={out['checkpoint']} metrics={out['metrics']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
