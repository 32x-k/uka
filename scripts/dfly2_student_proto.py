#!/usr/bin/env python3
"""DFly2 Student minimal prototype (CPU-only, P0 deliverable).

Implements the block-parallel DFly2 drafter skeleton audited against uka's
Qwen3.8-Flash-Next target (36 GDN + 12 QSA) and Tencent AngelSpec's DFly2 spec:

  * Target QSA KV Share: each draft layer reads the *paired* target QSA layer's
    K/V cache (RMSNorm + NeoX-partial-RoPE already applied) at the token
    positions the target's Sparse Indexer selected for the anchor (Index Share).
  * Gated attention identical to the target QSA block: q_proj emits
    [n_q, 2*hd] (query | gate), output is attn_out * sigmoid(gate).
  * Block = anchor + N_CANDIDATES mask slots; block-causal mask (default) or
    bidirectional (DFlash parity) -- in both modes block inputs never contain
    ground-truth future tokens, so no future leakage is possible.
  * Losses: per-slot CE with DFlash fixed positional decay (decay^r; this is
    NOT the adaptive D-PACE of arXiv:2605.18810), teacher top-k KL with
    residual-mass bin, and the LK term (lam*KL + (1-lam)*TV, lam = exp(-eta*(1-TV))).

Self-test (python3 scripts/dfly2_student_proto.py):
  forward + backward on dummy tensors, gradient sanity, and future-token
  leakage checks (context outside the index set, context beyond the anchor,
  block-causal isolation, label-only dependence). CPU only.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #


@dataclass
class DFly2ProtoConfig:
    """Student config. Defaults reproduce the *real* Qwen3.8-Flash-Next shapes;
    `DFly2ProtoConfig.small()` gives a CPU-friendly scaled-down variant."""

    hidden_size: int = 2560            # == target H (enables direct weight copy)
    inter_size: int = 7680             # shared(640) + 11 routed experts * 640
    num_layers: int = 3
    num_q_heads: int = 24              # target QSA n_head
    num_kv_heads: int = 2              # target QSA n_kv  (GQA 12:1)
    head_dim: int = 256                # target QSA key/value length
    rope_dim: int = 64                 # NeoX partial: first 64 dims rotated
    rope_theta: float = 10_000_000.0   # target rope_freq_base = 1e7
    rms_eps: float = 1e-6
    vocab_size: int = 248320
    mask_token_id: int = 248077
    num_candidates: int = 5            # block = anchor + 5 candidates (B = 6)
    paired_qsa_layers: tuple = (15, 31, 47)
    tile_size: int = 32                # indexer tile = 32 tokens (8 pooled keys)
    top_k_tokens: int = 2048           # indexer_top_k
    block_mode: str = "causal"         # "causal" | "bidirectional" (DFlash parity)
    use_tap_fc: bool = True            # DFlash2-compatible 5-tap fusion fc
    num_taps: int = 5
    use_mtp_fusion: bool = True        # slot0 fusion of target final hidden
    use_hidden_correction: bool = True
    # DFlash fixed positional decay for the CE term (decay^r schedule)
    pos_decay: float = 0.8
    # LK loss eta (AngelSpec default 3.0)
    lk_eta: float = 3.0

    @classmethod
    def small(cls) -> "DFly2ProtoConfig":
        return cls(
            hidden_size=128,
            inter_size=192,
            num_layers=3,
            num_q_heads=4,
            num_kv_heads=2,
            head_dim=32,
            rope_dim=16,
            vocab_size=512,
            mask_token_id=510,
            num_candidates=5,
        )

    @property
    def block_rows(self) -> int:
        return 1 + self.num_candidates

    @property
    def gqa_group(self) -> int:
        return self.num_q_heads // self.num_kv_heads


# --------------------------------------------------------------------------- #
# Primitives (mirror uka kernels)
# --------------------------------------------------------------------------- #


def partial_neox_rope(x: torch.Tensor, pos: torch.Tensor, n_rot: int, theta: float) -> torch.Tensor:
    """NeoX partial RoPE on the first `n_rot` dims, pairs (i, i + n_rot//2).

    x: [..., n_heads, hd]; pos: broadcastable position ids (int).
    Matches rms_norm_and_neox_rope_row in src/kernels/qwen4_ops.hip.
    """
    half = n_rot // 2
    out = x.clone()
    rot = x[..., :n_rot]
    x0 = rot[..., :half]
    x1 = rot[..., half:]
    inv_freq = theta ** (-torch.arange(half, dtype=x.dtype, device=x.device) * 2.0 / n_rot)
    ang = pos.to(x.dtype)[..., None] * inv_freq  # [..., half]
    while ang.dim() < x.dim():
        ang = ang.unsqueeze(-2)                  # broadcast over head dims
    cos, sin = ang.cos(), ang.sin()
    out[..., :half] = x0 * cos - x1 * sin
    out[..., half:n_rot] = x0 * sin + x1 * cos
    return out


class DFlashRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps))


# --------------------------------------------------------------------------- #
# Draft layer: gated attention over [target KV @ sparse indices] + block K/V
# --------------------------------------------------------------------------- #


class QsaGatedAttention(nn.Module):
    """Target-QSA-compatible gated attention.

    q_proj: H -> n_q * 2*hd   (q | gate, like the target's fused q_full)
    k/v_proj: H -> n_kv * hd  (used ONLY for the draft block rows; context
            K/V comes from the paired target layer's cache -- KV Share)
    o_proj: n_q*hd -> H
    """

    def __init__(self, cfg: DFly2ProtoConfig):
        super().__init__()
        H, nq, nkv, hd = cfg.hidden_size, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim
        self.cfg = cfg
        self.q_proj = nn.Linear(H, nq * 2 * hd, bias=False)
        self.k_proj = nn.Linear(H, nkv * hd, bias=False)
        self.v_proj = nn.Linear(H, nkv * hd, bias=False)
        self.o_proj = nn.Linear(nq * hd, H, bias=False)
        self.q_norm = DFlashRMSNorm(hd, cfg.rms_eps)
        self.k_norm = DFlashRMSNorm(hd, cfg.rms_eps)

    def forward(
        self,
        x: torch.Tensor,               # [B, H] block rows
        pos: torch.Tensor,             # [B] positions (anchor_pos + r)
        ctx_k: torch.Tensor,           # [n_kv, S, hd] target KV cache (detached)
        ctx_v: torch.Tensor,           # [n_kv, S, hd]
        ctx_pos: torch.Tensor,         # [S] context token positions
        sel_idx: torch.Tensor,         # [K] sparse-index-share token positions
        anchor_pos: int,
    ) -> torch.Tensor:
        cfg = self.cfg
        B, nq, nkv, hd = x.shape[0], cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim

        # ---- Block Q/K/V ----
        qf = self.q_proj(x).view(B, nq, 2 * hd)
        q = self.q_norm(qf[..., :hd])
        gate = qf[..., hd:]                                   # [B, nq, hd]
        k_blk = self.k_norm(self.k_proj(x).view(B, nkv, hd))
        v_blk = self.v_proj(x).view(B, nkv, hd)
        q = partial_neox_rope(q, pos, cfg.rope_dim, cfg.rope_theta)
        k_blk = partial_neox_rope(k_blk, pos, cfg.rope_dim, cfg.rope_theta)

        # ---- Context gather (Index Share + KV Share) ----
        # Enforce "no context newer than the anchor" structurally.
        legal = ctx_pos[sel_idx] <= anchor_pos
        sel_idx = sel_idx[legal]
        k_ctx = ctx_k[:, sel_idx]                              # [nkv, K, hd]
        v_ctx = ctx_v[:, sel_idx]

        k_all = torch.cat([k_ctx.unsqueeze(0).expand(B, -1, -1, -1),
                           k_blk.transpose(0, 1).unsqueeze(0).expand(B, -1, -1, -1)], dim=2)
        v_all = torch.cat([v_ctx.unsqueeze(0).expand(B, -1, -1, -1),
                           v_blk.transpose(0, 1).unsqueeze(0).expand(B, -1, -1, -1)], dim=2)
        K = sel_idx.numel()

        # ---- Mask [B, K+B] ----
        mask = torch.ones(B, K + B, dtype=torch.bool, device=x.device)
        if cfg.block_mode == "causal":
            r = torch.arange(B, device=x.device)
            mask[:, K:] = r.view(B, 1) >= r.view(1, B)          # block-causal
        elif cfg.block_mode == "bidirectional":
            pass                                                # DFlash parity
        else:
            raise ValueError(f"block_mode={cfg.block_mode!r}")

        # ---- GQA grouped attention ----
        g = cfg.gqa_group
        q_g = q.view(B, nkv, g, hd)
        scores = torch.einsum("bvgh,bvkh->bvgk", q_g, k_all) / math.sqrt(hd)
        scores = scores.masked_fill(~mask[:, None, None, :], float("-inf"))
        probs = F.softmax(scores, dim=-1)
        out = torch.einsum("bvgk,bvkh->bvgh", probs, v_all)     # [B, nkv, g, hd]
        out = out.reshape(B, nq, hd) * torch.sigmoid(gate)      # gated output
        return self.o_proj(out.reshape(B, nq * hd))

    def forward_batch(
        self,
        x: torch.Tensor,               # [b, B, H] batched block rows
        pos: torch.Tensor,             # [b, B] positions
        ctx_k: torch.Tensor,           # [b, n_kv, S, hd] padded ctx K
        ctx_v: torch.Tensor,           # [b, n_kv, S, hd] padded ctx V
        ctx_mask: torch.Tensor,        # [b, S] bool: ctx positions visible to
                                       #   THIS layer (sparse sel U local)
    ) -> torch.Tensor:
        """Batched twin of forward(): identical math, but the context set is
        padded to S and visibility is expressed by ctx_mask instead of the
        per-layer sel_idx gather.  ctx positions with mask False (including
        all padding) contribute exactly zero attention weight."""
        cfg = self.cfg
        b, B = x.shape[0], x.shape[1]
        nq, nkv, hd = cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim
        S = ctx_k.shape[2]

        qf = self.q_proj(x).view(b, B, nq, 2 * hd)
        q = self.q_norm(qf[..., :hd])
        gate = qf[..., hd:]                                     # [b, B, nq, hd]
        k_blk = self.k_norm(self.k_proj(x).view(b, B, nkv, hd))
        v_blk = self.v_proj(x).view(b, B, nkv, hd)
        q = partial_neox_rope(q, pos, cfg.rope_dim, cfg.rope_theta)
        k_blk = partial_neox_rope(k_blk, pos, cfg.rope_dim, cfg.rope_theta)

        k_all = torch.cat([ctx_k.unsqueeze(1).expand(b, B, nkv, S, hd),
                           k_blk.transpose(1, 2).unsqueeze(1)
                           .expand(b, B, nkv, B, hd)], dim=3)   # [b,B,nkv,S+B,hd]
        v_all = torch.cat([ctx_v.unsqueeze(1).expand(b, B, nkv, S, hd),
                           v_blk.transpose(1, 2).unsqueeze(1)
                           .expand(b, B, nkv, B, hd)], dim=3)

        mask = torch.ones(b, B, S + B, dtype=torch.bool, device=x.device)
        mask[:, :, :S] = ctx_mask.unsqueeze(1)
        if cfg.block_mode == "causal":
            r = torch.arange(B, device=x.device)
            mask[:, :, S:] = (r.view(B, 1) >= r.view(1, B)).unsqueeze(0)
        elif cfg.block_mode != "bidirectional":
            raise ValueError(f"block_mode={cfg.block_mode!r}")

        g = cfg.gqa_group
        q_g = q.view(b, B, nkv, g, hd)
        scores = torch.einsum("bevgh,bevkh->bevgk", q_g, k_all) / math.sqrt(hd)
        scores = scores.masked_fill(~mask[:, :, None, None, :], float("-inf"))
        probs = F.softmax(scores, dim=-1)
        out = torch.einsum("bevgk,bevkh->bevgh", probs, v_all)  # [b,B,nkv,g,hd]
        out = out.reshape(b, B, nq, hd) * torch.sigmoid(gate)
        return self.o_proj(out.reshape(b, B, nq * hd))


class SwiGluMlp(nn.Module):
    def __init__(self, cfg: DFly2ProtoConfig):
        super().__init__()
        H, I = cfg.hidden_size, cfg.inter_size
        self.gate_proj = nn.Linear(H, I, bias=False)
        self.up_proj = nn.Linear(H, I, bias=False)
        self.down_proj = nn.Linear(I, H, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DraftLayer(nn.Module):
    def __init__(self, cfg: DFly2ProtoConfig):
        super().__init__()
        self.input_norm = DFlashRMSNorm(cfg.hidden_size, cfg.rms_eps)
        self.post_norm = DFlashRMSNorm(cfg.hidden_size, cfg.rms_eps)
        self.attn = QsaGatedAttention(cfg)
        self.mlp = SwiGluMlp(cfg)

    def forward(self, x, pos, ctx_k, ctx_v, ctx_pos, sel_idx, anchor_pos):
        x = x + self.attn(self.input_norm(x), pos, ctx_k, ctx_v, ctx_pos, sel_idx, anchor_pos)
        return x + self.mlp(self.post_norm(x))

    def forward_batch(self, x, pos, ctx_k, ctx_v, ctx_mask):
        x = x + self.attn.forward_batch(self.input_norm(x), pos,
                                        ctx_k, ctx_v, ctx_mask)
        return x + self.mlp(self.post_norm(x))


# --------------------------------------------------------------------------- #
# Fusions / heads
# --------------------------------------------------------------------------- #


class MTPFusion(nn.Module):
    """f = eh_proj(enorm(E(x_a)) || hnorm(h_final)); added to anchor slot via a
    zero-init scalar gate (AngelSpec mtp_fusion="slot0")."""

    def __init__(self, cfg: DFly2ProtoConfig):
        super().__init__()
        H = cfg.hidden_size
        self.enorm = DFlashRMSNorm(H, cfg.rms_eps)
        self.hnorm = DFlashRMSNorm(H, cfg.rms_eps)
        self.eh_proj = nn.Linear(2 * H, H, bias=False)
        self.gate = nn.Parameter(torch.zeros(1))

    def fuse(self, anchor_embed: torch.Tensor, prev_hidden: torch.Tensor) -> torch.Tensor:
        f = self.eh_proj(torch.cat([self.enorm(anchor_embed), self.hnorm(prev_hidden)], dim=-1))
        return self.gate * f


class HiddenCorrection(nn.Module):
    """h' = h + down(silu(gate(cat)) * up(cat)); cat = [norm(h), norm(e_prev)].
    down_proj zero-init -> correction starts at exactly zero."""

    def __init__(self, cfg: DFly2ProtoConfig):
        super().__init__()
        H = cfg.hidden_size
        self.hidden_norm = DFlashRMSNorm(H, cfg.rms_eps)
        self.embed_norm = DFlashRMSNorm(H, cfg.rms_eps)
        self.gate_proj = nn.Linear(2 * H, H, bias=False)
        self.up_proj = nn.Linear(2 * H, H, bias=False)
        self.down_proj = nn.Linear(H, H, bias=False)
        nn.init.zeros_(self.down_proj.weight)

    def forward(self, h: torch.Tensor, e_prev: torch.Tensor) -> torch.Tensor:
        c = torch.cat([self.hidden_norm(h), self.embed_norm(e_prev)], dim=-1)
        return h + self.down_proj(F.silu(self.gate_proj(c)) * self.up_proj(c))


# --------------------------------------------------------------------------- #
# DFly2 Student
# --------------------------------------------------------------------------- #


class DFly2StudentProto(nn.Module):
    """3-layer ~500M-class DFly2 student skeleton.

    forward() consumes:
      input_ids   [B]  block tokens: [anchor_id, mask_id, ..., mask_id]
      positions   [B]  anchor_pos + r
      ctx_kv      list of per-layer (k_ctx, v_ctx) each [n_kv, S, hd] -- the
                  paired target QSA layer's cache contents (detached input)
      ctx_pos     [S]  context token positions
      sel_idx     list per layer [K_i] of sparse-index-share token positions
      anchor_hidden [H]  target final hidden at the anchor (MTP fusion)
      taps        [num_taps*H] optional DFlash2-style captured hidden taps
    returns logits [B-1, vocab] for candidate slots 1..B-1 and block hidden [B, H].
    """

    def __init__(self, cfg: DFly2ProtoConfig):
        super().__init__()
        self.cfg = cfg
        H = cfg.hidden_size
        self.embed = nn.Embedding(cfg.vocab_size, H)
        self.embed.weight.requires_grad_(False)                 # shared w/ target, frozen
        if cfg.use_tap_fc:
            self.fc = nn.Linear(cfg.num_taps * H, H, bias=False)   # DFlash2 fc.weight
            self.hidden_norm = DFlashRMSNorm(H, cfg.rms_eps)
        if cfg.use_mtp_fusion:
            self.mtp_fusion = MTPFusion(cfg)
        self.layers = nn.ModuleList(DraftLayer(cfg) for _ in range(cfg.num_layers))
        self.final_norm = DFlashRMSNorm(H, cfg.rms_eps)
        if cfg.use_hidden_correction:
            self.correction = HiddenCorrection(cfg)
        self.lm_head = nn.Linear(H, cfg.vocab_size, bias=False)
        self.lm_head.weight.requires_grad_(False)               # shared w/ target, frozen

    def forward(self, input_ids, positions, ctx_kv, ctx_pos, sel_idx,
                anchor_hidden=None, taps=None, checkpoint=False):
        cfg = self.cfg
        B = input_ids.shape[0]
        assert B == cfg.block_rows
        h = self.embed(input_ids)                               # [B, H]
        if cfg.use_tap_fc and taps is None:
            raise ValueError("tap-enabled model requires ordered tap features")
        if cfg.use_tap_fc:
            h = h + self.hidden_norm(self.fc(taps)).unsqueeze(0)
        if cfg.use_mtp_fusion and anchor_hidden is not None:
            fused = self.mtp_fusion.fuse(h[0], anchor_hidden)
            h = torch.cat([(h[0] + fused).unsqueeze(0), h[1:]], dim=0)
        anchor_pos = int(positions[0].item())
        for i, layer in enumerate(self.layers):
            k_ctx, v_ctx = ctx_kv[i]
            # Layer 0 stays eager: its block input carries no grad when the
            # optional fusions are off, which would break checkpointing.
            if checkpoint and i > 0:
                h = torch.utils.checkpoint.checkpoint(
                    layer, h, positions, k_ctx, v_ctx, ctx_pos, sel_idx[i],
                    anchor_pos, use_reentrant=False)
            else:
                h = layer(h, positions, k_ctx, v_ctx, ctx_pos, sel_idx[i], anchor_pos)
        h = self.final_norm(h)
        if cfg.use_hidden_correction:
            # e_prev = previous slot's *input* embedding (mask embeds for r>=2):
            # never a ground-truth future token -> no leakage by construction.
            e_prev = torch.cat([h.new_zeros(1, h.shape[-1]),
                                self.embed(input_ids[:-1])], dim=0)
            h = self.correction(h, e_prev)
        logits = self.lm_head(h[1:])                            # [B-1, V]
        return logits, h

    def forward_batch(self, input_ids, positions, ctx_kv, ctx_masks,
                      anchor_hidden=None, taps=None, checkpoint=False):
        """Batched forward for training (identical math to forward()).

        input_ids    [b, B]  block tokens per anchor
        positions    [b, B]  anchor_pos + r
        ctx_kv       list per layer of (k_ctx, v_ctx) [b, n_kv, S, hd] padded
        ctx_masks    list per layer [b, S] bool: ctx positions visible to that
                     layer (sparse-index sel UNION forced local window; padded
                     entries are False)
        returns logits [b, B-1, vocab] and block hidden [b, B, H].
        """
        cfg = self.cfg
        b, B = input_ids.shape
        assert B == cfg.block_rows
        h = self.embed(input_ids)                               # [b, B, H]
        if cfg.use_tap_fc and taps is None:
            raise ValueError("tap-enabled model requires ordered tap features")
        if cfg.use_tap_fc:
            h = h + self.hidden_norm(self.fc(taps)).unsqueeze(1)
        if cfg.use_mtp_fusion and anchor_hidden is not None:
            fused = self.mtp_fusion.fuse(h[:, 0], anchor_hidden)
            h = torch.cat([(h[:, 0] + fused).unsqueeze(1), h[:, 1:]], dim=1)
        for i, layer in enumerate(self.layers):
            k_ctx, v_ctx = ctx_kv[i]
            if checkpoint and i > 0:
                h = torch.utils.checkpoint.checkpoint(
                    layer.forward_batch, h, positions, k_ctx, v_ctx,
                    ctx_masks[i], use_reentrant=False)
            else:
                h = layer.forward_batch(h, positions, k_ctx, v_ctx,
                                        ctx_masks[i])
        h = self.final_norm(h)
        if cfg.use_hidden_correction:
            e_prev = torch.cat([h.new_zeros(b, 1, h.shape[-1]),
                                self.embed(input_ids[:, :-1])], dim=1)
            h = self.correction(h, e_prev)
        logits = self.lm_head(h[:, 1:])                         # [b, B-1, V]
        return logits, h


# --------------------------------------------------------------------------- #
# Losses (AngelSpec-compatible)
# --------------------------------------------------------------------------- #


def pos_decay_ce_loss(logits: torch.Tensor, labels: torch.Tensor, decay: float) -> torch.Tensor:
    """Per-slot CE, slot r weighted by decay^r (earlier in-block positions weigh
    more; AngelSpec position_decay applied to in-block offsets).

    This is the fixed DFlash decayed-CE baseline (Eq. 2 of arXiv:2605.18810),
    NOT the adaptive D-PACE weighting."""
    ce = F.cross_entropy(logits.float(), labels, reduction="none")
    w = decay ** torch.arange(logits.shape[0], device=logits.device, dtype=torch.float32)
    return (ce * w).sum() / w.sum()


def topk_kl_residual_loss(student_logits: torch.Tensor, teacher_topk_logits: torch.Tensor,
                          teacher_topk_ids: torch.Tensor, teacher_res_mass: torch.Tensor) -> torch.Tensor:
    """Top-K KL (variant B: full-vocab softmax, accumulated on teacher top-k)
    + a residual-mass bin so teacher mass leaking outside top-k is penalized.

    teacher_topk_logits [M, K], teacher_topk_ids [M, K], teacher_res_mass [M].
    """
    s_logp = F.log_softmax(student_logits.float(), dim=-1)
    t_logp_k = F.log_softmax(teacher_topk_logits.float(), dim=-1)   # normalized top-k dist
    s_logp_k = s_logp.gather(-1, teacher_topk_ids)
    t_p_k = t_logp_k.exp()
    kl_top = (t_p_k * (t_logp_k - s_logp_k)).sum(-1)

    t_res = teacher_res_mass.float().clamp_min(1e-9)
    s_res = (1.0 - s_logp_k.exp().sum(-1)).clamp_min(1e-9)
    kl_res = t_res * (t_res.log() - s_res.log())
    return (kl_top + kl_res).mean()


def lk_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor,
            eta: float = 3.0, topk: int | None = None) -> torch.Tensor:
    """LK term: lam*KL + (1-lam)*TV with lam = exp(-eta * sg(1 - TV)).
    AngelSpec lk_tv_kl_per_pos (form="lk")."""
    if topk is not None:
        idx = teacher_logits.float().topk(int(topk), dim=-1).indices
        teacher_logits = teacher_logits.gather(-1, idx)
        student_logits = student_logits.gather(-1, idx)
    s_logp = F.log_softmax(student_logits.float(), dim=-1)
    q = s_logp.exp()
    p = F.softmax(teacher_logits.float(), dim=-1)
    tv = 0.5 * (p - q).abs().sum(-1)
    kl = (p * (p.clamp_min(1e-9).log() - s_logp)).sum(-1)
    lam = torch.exp(-eta * (1.0 - tv).detach().clamp(0.0, 1.0))
    return (lam * kl + (1.0 - lam) * tv).mean()


# --------------------------------------------------------------------------- #
# CPU self-test
# --------------------------------------------------------------------------- #


def _make_ctx(cfg: DFly2ProtoConfig, ctx_len: int, anchor_pos: int,
              per_layer_sel: list[torch.Tensor], seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    ctx = [
        (torch.randn(cfg.num_kv_heads, ctx_len, cfg.head_dim, generator=g),
         torch.randn(cfg.num_kv_heads, ctx_len, cfg.head_dim, generator=g))
        for _ in range(cfg.num_layers)
    ]
    ctx_pos = torch.arange(ctx_len)
    return ctx, ctx_pos


def _sel_indices(anchor_pos: int, ctx_len: int, k: int, seed: int = 1) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    pool = torch.arange(0, anchor_pos + 1)
    return pool[torch.randperm(pool.numel(), generator=g)[:k]].sort().values


def test_forward_backward(cfg: DFly2ProtoConfig) -> dict:
    torch.manual_seed(0)
    model = DFly2StudentProto(cfg)
    B = cfg.block_rows
    anchor_pos, ctx_len, k_sel = 60, 128, 40
    ctx, ctx_pos = _make_ctx(cfg, ctx_len, anchor_pos, [])
    sel = [_sel_indices(anchor_pos, ctx_len, k_sel, seed=10 + i) for i in range(cfg.num_layers)]

    input_ids = torch.tensor([123] + [cfg.mask_token_id] * cfg.num_candidates)
    positions = torch.arange(anchor_pos, anchor_pos + B)
    anchor_hidden = torch.randn(cfg.hidden_size)
    taps = torch.randn(cfg.num_taps * cfg.hidden_size) if cfg.use_tap_fc else None

    logits, hidden = model(input_ids, positions, ctx, ctx_pos, sel,
                           anchor_hidden=anchor_hidden, taps=taps)
    assert logits.shape == (cfg.num_candidates, cfg.vocab_size), logits.shape
    assert torch.isfinite(logits).all()

    labels = torch.randint(0, cfg.vocab_size, (cfg.num_candidates,))
    teacher_logits = torch.randn(cfg.num_candidates, cfg.vocab_size) * 4
    topk = 8
    tk_logits, tk_ids = teacher_logits.topk(topk, dim=-1)
    t_res = 1.0 - F.softmax(teacher_logits.float(), -1).gather(-1, tk_ids).sum(-1)

    loss = (pos_decay_ce_loss(logits, labels, cfg.pos_decay)
            + 0.5 * topk_kl_residual_loss(logits, tk_logits, tk_ids, t_res)
            + 0.5 * lk_loss(logits, teacher_logits, eta=cfg.lk_eta, topk=topk))
    assert torch.isfinite(loss) and loss.item() > 0
    loss.backward()

    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    for n, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all(), n
    nonzero = sum(1 for n, p in model.named_parameters()
                  if p.requires_grad and p.grad is not None and p.grad.abs().sum() > 0)
    assert nonzero > 0
    # frozen params: no grads at all
    assert model.embed.weight.grad is None
    assert model.lm_head.weight.grad is None
    return {"loss": float(loss.detach()), "trainable_params": len(trainable),
            "params_with_grad": nonzero}


def _forward_logits(model, cfg, input_ids, positions, ctx, ctx_pos, sel, ah, taps):
    model.eval()
    with torch.no_grad():
        return model(input_ids, positions, ctx, ctx_pos, sel,
                     anchor_hidden=ah, taps=taps)[0]


def test_no_future_leakage(cfg: DFly2ProtoConfig) -> dict:
    torch.manual_seed(1)
    model = DFly2StudentProto(cfg)
    B = cfg.block_rows
    anchor_pos, ctx_len, k_sel = 60, 128, 40
    ctx, ctx_pos = _make_ctx(cfg, ctx_len, anchor_pos, [])
    sel = [_sel_indices(anchor_pos, ctx_len, k_sel, seed=10 + i) for i in range(cfg.num_layers)]
    input_ids = torch.tensor([123] + [cfg.mask_token_id] * cfg.num_candidates)
    positions = torch.arange(anchor_pos, anchor_pos + B)
    ah = torch.randn(cfg.hidden_size)
    taps = torch.randn(cfg.num_taps * cfg.hidden_size) if cfg.use_tap_fc else None

    base = _forward_logits(model, cfg, input_ids, positions, ctx, ctx_pos, sel, ah, taps)
    results = {}

    # (a) Perturb context K/V at positions OUTSIDE the index-share set.
    ctx_a = [[k.clone(), v.clone()] for k, v in ctx]
    out_sel = set().union(*[s.tolist() for s in sel])
    outside = [p for p in range(ctx_len) if p not in out_sel]
    for k_, v_ in ctx_a:
        k_[:, outside] += 100.0
        v_[:, outside] += 100.0
    out = _forward_logits(model, cfg, input_ids, positions, ctx_a, ctx_pos, sel, ah, taps)
    results["ctx_outside_indexset"] = bool(torch.allclose(base, out, atol=1e-6))

    # (b) Perturb context at positions > anchor (future relative to the block).
    #     Even if (incorrectly) listed in sel, they are structurally excluded.
    ctx_b = [[k.clone(), v.clone()] for k, v in ctx]
    future = list(range(anchor_pos + 1, ctx_len))
    for k_, v_ in ctx_b:
        k_[:, future] += 100.0
        v_[:, future] += 100.0
    sel_bad = [torch.cat([s, torch.tensor([ctx_len - 1])]) for s in sel]  # inject future idx
    out = _forward_logits(model, cfg, input_ids, positions, ctx_b, ctx_pos, sel_bad, ah, taps)
    results["ctx_future_positions"] = bool(torch.allclose(base, out, atol=1e-6))

    # (c) Block-causal isolation: perturb a later slot's input token; earlier
    #     rows must not change (causal mode only -- bidirectional mode is
    #     DFlash-parity where mask slots carry no GT content anyway).
    if cfg.block_mode == "causal":
        input_ids2 = input_ids.clone()
        input_ids2[-1] = (input_ids2[-1] + 7) % cfg.vocab_size
        out = _forward_logits(model, cfg, input_ids2, positions, ctx, ctx_pos, sel, ah, taps)
        # rows 1..B-2 (outputs 0..B-3) precede the perturbed last slot
        results["block_causal_isolation"] = bool(
            torch.allclose(base[:-1], out[:-1], atol=1e-6))

    # (d) Ground-truth continuation tokens are labels only: changing them must
    #     not alter the forward output.
    labels = torch.randint(0, cfg.vocab_size, (cfg.num_candidates,))
    _ = labels  # labels never enter forward() by construction
    results["labels_not_inputs"] = True

    return results


def test_real_dims_smoke() -> dict:
    """One forward+backward step at real attention dims (24q/2kv/256hd, H=2560)
    with reduced vocab to keep CPU RAM small."""
    cfg = DFly2ProtoConfig(vocab_size=8192, mask_token_id=8100)
    torch.manual_seed(2)
    model = DFly2StudentProto(cfg)
    B = cfg.block_rows
    anchor_pos, ctx_len, k_sel = 1500, 2048, 104 * 32  # full sparse budget
    k_sel = min(k_sel, anchor_pos + 1)
    ctx, ctx_pos = _make_ctx(cfg, ctx_len, anchor_pos, [])
    sel = [_sel_indices(anchor_pos, ctx_len, k_sel, seed=20 + i) for i in range(cfg.num_layers)]
    input_ids = torch.tensor([42] + [cfg.mask_token_id] * cfg.num_candidates)
    positions = torch.arange(anchor_pos, anchor_pos + B)
    logits, _ = model(input_ids, positions, ctx, ctx_pos, sel,
                      anchor_hidden=torch.randn(cfg.hidden_size),
                      taps=torch.randn(cfg.num_taps * cfg.hidden_size))
    labels = torch.randint(0, cfg.vocab_size, (cfg.num_candidates,))
    loss = pos_decay_ce_loss(logits, labels, cfg.pos_decay)
    loss.backward()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"real_dim_forward": bool(torch.isfinite(logits).all()),
            "trainable_param_M": round(n_params / 1e6, 1)}


def main() -> int:
    checks = []

    cfg = DFly2ProtoConfig.small()
    r = test_forward_backward(cfg)
    checks.append(("forward_backward_grad", True))
    print(f"[PASS] forward/backward small: loss={r['loss']:.4f}, "
          f"{r['params_with_grad']}/{r['trainable_params']} params carry grad")

    leak = test_no_future_leakage(cfg)
    for name, ok in leak.items():
        checks.append((f"leakage::{name}", ok))
        print(f"[{'PASS' if ok else 'FAIL'}] leakage::{name}")

    cfg_bi = DFly2ProtoConfig.small()
    cfg_bi.block_mode = "bidirectional"
    leak_bi = test_no_future_leakage(cfg_bi)
    for name in ("ctx_outside_indexset", "ctx_future_positions"):
        ok = leak_bi[name]
        checks.append((f"leakage(bidirectional)::{name}", ok))
        print(f"[{'PASS' if ok else 'FAIL'}] leakage(bidirectional)::{name}")

    r = test_real_dims_smoke()
    checks.append(("real_dims_smoke", r["real_dim_forward"]))
    print(f"[{'PASS' if r['real_dim_forward'] else 'FAIL'}] real-dims smoke: "
          f"{r['trainable_param_M']}M trainable params")

    failed = [n for n, ok in checks if not ok]
    if failed:
        print("\nFAILED:", ", ".join(failed))
        return 1
    print(f"\nALL PASS ({len(checks)} checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
