#!/usr/bin/env python3
"""DFly2 draft-forward parity check (CPU, numpy-only — no torch required).

Mirrors scripts/dfly2_student_proto.py forward_batch() op-for-op and compares
its logits against the C++ host reference (dfly2_draft_forward). Usage:

    ./build/uka-dfly2-forward-test --dump <dir>
    python3 scripts/dfly2_parity_check.py <dir>

<dir> must contain model.safetensors + meta.json + the .npy dump produced by
the test's --dump mode. Exits non-zero on mismatch.

Semantic notes vs the torch proto (verified against the checkpoint contract
enforced by Dfly2Loader):
  * mtp_fusion has NO scalar gate tensor in the checkpoint format — the fused
    vector is added unscaled (gate == 1). The proto's nn.Parameter gate only
    exists for training.
  * ctx visibility is expressed as a boolean mask over the committed KV rows
    (sparse-index selection UNION forced local window, all <= anchor_pos),
    matching proto.forward_batch's ctx_mask argument.
"""

from __future__ import annotations

import json
import math
import struct
import sys

import numpy as np

RTOL = 2e-3  # fp32 accumulation-order slack; structural bugs dwarf this


def load_safetensors(path: str) -> dict:
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
        blob = f.read()
    out = {}
    for name, meta in hdr.items():
        s, e = meta["data_offsets"]
        raw = blob[s:e]
        dt = meta["dtype"]
        if dt == "F32":
            a = np.frombuffer(raw, dtype=np.float32)
        elif dt == "F16":
            a = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        elif dt == "BF16":
            u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
            a = u.view(np.float32)
        else:
            raise ValueError(f"{name}: unsupported dtype {dt}")
        out[name] = a.reshape(meta["shape"]).astype(np.float32, copy=False)
    return out


def rmsnorm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    return w * (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps))


def rope(x: np.ndarray, pos: np.ndarray, n_rot: int, theta: float) -> np.ndarray:
    """NeoX partial RoPE, pairs (i, i + n_rot//2) — proto.partial_neox_rope."""
    half = n_rot // 2
    out = x.copy()
    inv = theta ** (-np.arange(half, dtype=np.float32) * 2.0 / n_rot)
    ang = pos.astype(np.float32)[..., None] * inv          # [B, half]
    ang = np.expand_dims(ang, axis=1)                      # broadcast heads
    cos, sin = np.cos(ang), np.sin(ang)
    x0, x1 = x[..., :half], x[..., half:n_rot]
    out[..., :half] = x0 * cos - x1 * sin
    out[..., half:n_rot] = x0 * sin + x1 * cos
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def forward(W: dict, m: dict, d: dict, block_kv_fp16: bool = False) -> np.ndarray:
    # block_kv_fp16 models the GPU forward's storage contract: block Q (post
    # norm+rope), the raw gate half, and block K/V are staged as fp16 (the
    # same format the committed KV cache uses) before attention reads them.
    H, hd = m["hidden_size"], m["head_dim"]
    nq, nkv, grp = m["num_q_heads"], m["num_kv_heads"], m["num_q_heads"] // m["num_kv_heads"]
    B, eps = m["block_rows"], float(m["rms_eps"])

    ids, pos = d["input_ids"], d["positions"]
    h = W["token_embd.weight"][ids]                        # [B, H]

    if m["use_tap_fc"]:
        h = h + rmsnorm(W["fc.weight"] @ d["taps"].reshape(-1), W["hidden_norm.weight"], eps)

    if m["use_mtp_fusion"]:
        cat = np.concatenate([
            rmsnorm(h[0], W["mtp_fusion.e_norm.weight"], eps),
            rmsnorm(d["anchor_hidden"], W["mtp_fusion.h_norm.weight"], eps)])
        h[0] = h[0] + W["mtp_fusion.eh_proj.weight"] @ cat  # no scalar gate in ckpt

    for li in range(m["num_layers"]):
        p = f"layers.{li}."
        xn = rmsnorm(h, W[p + "input_layernorm.weight"], eps)
        qf = (W[p + "self_attn.q_proj.weight"] @ xn.T).T.reshape(B, nq, 2 * hd)
        q = rmsnorm(qf[..., :hd], W[p + "self_attn.q_norm.weight"], eps)
        gate = qf[..., hd:]
        kb = rmsnorm((W[p + "self_attn.k_proj.weight"] @ xn.T).T.reshape(B, nkv, hd),
                     W[p + "self_attn.k_norm.weight"], eps)
        vb = (W[p + "self_attn.v_proj.weight"] @ xn.T).T.reshape(B, nkv, hd)
        q = rope(q, pos, m["rope_dim"], float(m["rope_theta"]))
        kb = rope(kb, pos, m["rope_dim"], float(m["rope_theta"]))
        if block_kv_fp16:
            q = q.astype(np.float16).astype(np.float32)
            kb = kb.astype(np.float16).astype(np.float32)
            vb = vb.astype(np.float16).astype(np.float32)
            gate = gate.astype(np.float16).astype(np.float32)

        # Context = committed KV rows where ctx_mask is set (sel U local,
        # all <= anchor). Rows beyond the mask contribute zero weight.
        ck_, cv_, cmask = d[f"ctx{li}_k"], d[f"ctx{li}_v"], d[f"ctx{li}_mask"]
        S = ck_.shape[1]
        k_all = np.concatenate(
            [np.broadcast_to(ck_[:, None], (nkv, B, S, hd)),
             np.broadcast_to(kb.transpose(1, 0, 2)[:, None], (nkv, B, B, hd))],
            axis=2).transpose(1, 0, 2, 3)                   # [B, nkv, S+B, hd]
        v_all = np.concatenate(
            [np.broadcast_to(cv_[:, None], (nkv, B, S, hd)),
             np.broadcast_to(vb.transpose(1, 0, 2)[:, None], (nkv, B, B, hd))],
            axis=2).transpose(1, 0, 2, 3)

        mask = np.ones((B, S + B), dtype=bool)
        mask[:, :S] = np.broadcast_to(cmask.astype(bool), (B, S))
        if m["block_mode"] == "causal":
            r = np.arange(B)
            mask[:, S:] = r[:, None] >= r[None, :]

        q_g = q.reshape(B, nkv, grp, hd)
        sc = np.einsum("bvgh,bvkh->bvgk", q_g, k_all) / math.sqrt(hd)
        sc = np.where(mask[:, None, None, :], sc, -np.inf)
        pr = np.exp(sc - sc.max(axis=-1, keepdims=True))
        pr = pr / pr.sum(axis=-1, keepdims=True)
        ao = np.einsum("bvgk,bvkh->bvgh", pr, v_all).reshape(B, nq, hd)
        ao = ao * sigmoid(gate)
        h = h + (W[p + "self_attn.o_proj.weight"] @ ao.reshape(B, nq * hd).T).T

        x2 = rmsnorm(h, W[p + "post_attention_layernorm.weight"], eps)
        gg = (W[p + "mlp.gate_proj.weight"] @ x2.T).T
        uu = (W[p + "mlp.up_proj.weight"] @ x2.T).T
        h = h + (W[p + "mlp.down_proj.weight"] @ (silu(gg) * uu).T).T

    hn = rmsnorm(h, W["norm.weight"], eps)
    if m["use_hidden_correction"]:
        e_prev = np.concatenate(
            [np.zeros((1, H), dtype=np.float32), W["token_embd.weight"][ids[:-1]]], axis=0)
        for r in range(B):
            cat = np.concatenate([
                rmsnorm(hn[r], W["hidden_correction.h_norm.weight"], eps),
                rmsnorm(e_prev[r], W["hidden_correction.e_norm.weight"], eps)])
            gg = W["hidden_correction.gate_proj.weight"] @ cat
            uu = W["hidden_correction.up_proj.weight"] @ cat
            hn[r] = hn[r] + W["hidden_correction.down_proj.weight"] @ (silu(gg) * uu)

    lm = W.get("lm_head.weight", W.get("output.weight", W["token_embd.weight"]))
    return (lm @ hn[1:].T).T                             # [B-1, V]


def main() -> int:
    d = sys.argv[1]
    W = load_safetensors(f"{d}/model.safetensors")
    m = json.load(open(f"{d}/meta.json"))
    data = {
        "input_ids": np.load(f"{d}/input_ids.npy"),
        "positions": np.load(f"{d}/positions.npy"),
        "anchor_hidden": np.load(f"{d}/anchor_hidden.npy"),
        "taps": np.load(f"{d}/taps.npy"),
    }
    for i in range(m["n_pairs"]):
        data[f"ctx{i}_k"] = np.load(f"{d}/ctx{i}_k.npy")
        data[f"ctx{i}_v"] = np.load(f"{d}/ctx{i}_v.npy")
        data[f"ctx{i}_mask"] = np.load(f"{d}/ctx{i}_mask.npy")

    got = forward(W, m, data)
    ref = np.load(f"{d}/logits.npy")
    if got.shape != ref.shape:
        print(f"FAIL: shape {got.shape} vs {ref.shape}")
        return 1
    err = np.abs(got - ref)
    bound = RTOL * np.maximum(1.0, np.abs(ref))
    n_bad = int((err > bound).sum())
    print(f"logits: shape={got.shape} max_err={err.max():.6g} "
          f"violations={n_bad}/{err.size} (rtol={RTOL})")
    if n_bad:
        idx = np.unravel_index(np.argmax(err), err.shape)
        print(f"  worst at {idx}: got {got[idx]:.6f} want {ref[idx]:.6f}")
        print("PARITY: FAIL")
        return 1
    print("PARITY: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
