#!/usr/bin/env python3
"""DFly2 teacher-export shard reader (P1).

Reads the append-only shard format written by uka's --export-dfly2 path
(include/uka/dfly2_export.hpp, docs/DFLY2_DISTILL_DESIGN.md §3):

    teacher_export/
      meta.json
      shard_00000.bin   256B header (magic/version/dims/CRC32) + records
      shard_00000.idx   256B header + per-record (offset, length) u64 table

`Dfly2ShardReader.record(i)` returns a dict of numpy arrays; when torch is
installed `to_torch=True` converts them to torch tensors (fp16 preserved).
The sparse variable region is stored per paired QSA layer as
[cnt_0..cnt_{P-1}] followed by each list's tile ids ("per_paired_layer_cnt_i32");
`expand_tiles()` maps tile ids to token positions and enforces
position <= anchor_pos (structural no-future-context rule).

CLI:
    dfly2_shard_reader.py --head DIR [N]      print a summary of the first N records
    dfly2_shard_reader.py --dump DIR I        dump record I fields
    dfly2_shard_reader.py --verify DIR        regenerate the deterministic
        gen_v1 stream described by DIR/dfly2_test_manifest.json and compare
        every field (used by uka-dfly2-export-test; numpy only, CPU only)
"""

from __future__ import annotations

import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

try:
    import torch  # optional; records stay numpy-based without it
except ImportError:  # pragma: no cover - depends on environment
    torch = None

BIN_MAGIC = b"DFLY2SHD"
IDX_MAGIC = b"DFLY2IDX"
FORMAT_VERSION = 1
HEADER_BYTES = 256
IDX_ENTRY_BYTES = 16

FLAG_SPARSE = 1 << 0
FLAG_KV = 1 << 1
FLAG_LOGITS = 1 << 2
FLAG_TAPS = 1 << 3
FLAG_KV_INT8 = 1 << 4
HDR_FLAG_TAPS = 1 << 0
HDR_FLAG_KV_INT8 = 1 << 1


def _crc32(b: bytes | memoryview) -> int:
    return zlib.crc32(bytes(b)) & 0xFFFFFFFF


class FormatError(ValueError):
    pass


def _parse_bin_header(buf: bytes, path: Path) -> dict:
    if len(buf) < HEADER_BYTES:
        raise FormatError(f"short shard header: {path}")
    if buf[:8] != BIN_MAGIC:
        raise FormatError(f"bad magic: {path}")
    (version, hsize, hidden, n_paired) = struct.unpack_from("<4I", buf, 8)
    paired = struct.unpack_from("<8i", buf, 24)
    (kv_heads, head_dim, topk, tile_size, sink, topk_tiles, local,
     flags, shard_index, fixed_bytes) = struct.unpack_from("<10I", buf, 56)
    (n_records, var_bytes, token_base, vocab, crc) = struct.unpack_from("<QQQII", buf, 96)
    if version != FORMAT_VERSION or hsize != HEADER_BYTES:
        raise FormatError(f"unsupported shard version: {path}")
    if crc != _crc32(buf[:124]):
        raise FormatError(f"shard header CRC mismatch: {path}")
    if not (0 < n_paired <= 8):
        raise FormatError(f"bad n_paired={n_paired}: {path}")
    return {
        "hidden_size": hidden, "n_paired": n_paired,
        "paired_layers": list(paired[:n_paired]),
        "kv_heads": kv_heads, "head_dim": head_dim, "topk": topk,
        "tile_size": tile_size, "sink_tiles": sink, "topk_tiles": topk_tiles,
        "local_tiles": local, "flags": flags, "shard_index": shard_index,
        "fixed_record_bytes": fixed_bytes, "n_records": n_records,
        "var_bytes": var_bytes, "token_base": token_base, "vocab": vocab,
    }


def _parse_idx_header(buf: bytes, path: Path) -> dict:
    if len(buf) < HEADER_BYTES or buf[:8] != IDX_MAGIC:
        raise FormatError(f"bad index header: {path}")
    (version, hsize, shard_index, entry_bytes) = struct.unpack_from("<4I", buf, 8)
    (n_records, token_base, crc) = struct.unpack_from("<QQI", buf, 24)
    if version != FORMAT_VERSION or hsize != HEADER_BYTES or entry_bytes != IDX_ENTRY_BYTES:
        raise FormatError(f"unsupported index header: {path}")
    if crc != _crc32(buf[:40]):
        raise FormatError(f"index header CRC mismatch: {path}")
    return {"shard_index": shard_index, "n_records": n_records, "token_base": token_base}


class _Shard:
    def __init__(self, bin_path: Path):
        self.bin_path = bin_path
        with open(bin_path, "rb") as f:
            self.header = _parse_bin_header(f.read(HEADER_BYTES), bin_path)
        idx_path = bin_path.with_suffix(".idx")
        raw = idx_path.read_bytes()
        ih = _parse_idx_header(raw[:HEADER_BYTES], idx_path)
        if ih["n_records"] != self.header["n_records"] or ih["token_base"] != self.header["token_base"]:
            raise FormatError(f"index/bin mismatch: {idx_path}")
        n = ih["n_records"]
        table = np.frombuffer(raw, dtype="<u8", count=n * 2, offset=HEADER_BYTES)
        if table.size != n * 2:
            raise FormatError(f"short index table: {idx_path}")
        self.offsets = table[0::2].astype(np.int64)
        self.lengths = table[1::2].astype(np.int64)

    def read(self, i: int) -> memoryview:
        with open(self.bin_path, "rb") as f:
            f.seek(int(self.offsets[i]))
            return memoryview(f.read(int(self.lengths[i])))


class Dfly2ShardReader:
    """Reader over a teacher_export directory (all shards, in order)."""

    def __init__(self, export_dir: str | Path, to_torch: bool = False):
        self.dir = Path(export_dir)
        meta_path = self.dir / "meta.json"
        self.meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        self.shards = [_Shard(p) for p in sorted(self.dir.glob("shard_*.bin"))]
        if not self.shards:
            raise FormatError(f"no shards in {self.dir}")
        h0 = self.shards[0].header
        self.hidden = h0["hidden_size"]
        self.n_paired = h0["n_paired"]
        self.paired_layers = h0["paired_layers"]
        self.kv_heads = h0["kv_heads"]
        self.head_dim = h0["head_dim"]
        self.topk = h0["topk"]
        self.tile_size = h0["tile_size"]
        self.vocab = h0["vocab"]
        self.has_taps = bool(h0["flags"] & HDR_FLAG_TAPS)
        self.fixed_bytes = h0["fixed_record_bytes"]
        self._cum = np.cumsum([s.header["n_records"] for s in self.shards])
        self.to_torch = to_torch and torch is not None

        # field offsets inside the fixed record part
        o = 12
        self._o_hidden = o; o += 2 * self.hidden
        self._o_kv = o;     o += 2 * self.n_paired * 2 * self.kv_heads * self.head_dim
        self._o_sp = o;     o += 8
        self._o_tid = o;    o += 4 * self.topk
        self._o_tlg = o;    o += 2 * self.topk
        self._o_res = o;    o += 4
        self._o_taps = o
        assert o + (2 * 5 * self.hidden if self.has_taps else 0) == self.fixed_bytes

    def __len__(self) -> int:
        return int(self._cum[-1])

    def _locate(self, i: int) -> tuple[_Shard, int]:
        if i < 0 or i >= len(self):
            raise IndexError(i)
        s = int(np.searchsorted(self._cum, i, side="right"))
        base = 0 if s == 0 else int(self._cum[s - 1])
        return self.shards[s], i - base

    @staticmethod
    def decode_sparse(raw: np.ndarray, n_paired: int) -> list[np.ndarray]:
        """Split the wire [cnt_P | ids...] region into per-layer tile-id lists."""
        if raw.size == 0:
            return [np.zeros(0, dtype=np.int32) for _ in range(n_paired)]
        if raw.size < n_paired:
            raise FormatError("sparse region shorter than cnt header")
        cnts = raw[:n_paired]
        if (cnts < 0).any() or n_paired + int(cnts.sum()) != raw.size:
            raise FormatError("malformed sparse region")
        out, at = [], n_paired
        for c in cnts:
            out.append(raw[at:at + int(c)])
            at += int(c)
        return out

    def expand_tiles(self, tile_ids: np.ndarray, anchor_pos: int) -> np.ndarray:
        """tile ids -> token positions (tile*32 + j), filtered to <= anchor_pos."""
        if tile_ids.size == 0:
            return tile_ids.astype(np.int64)
        pos = (tile_ids.astype(np.int64)[:, None] * self.tile_size
               + np.arange(self.tile_size))
        return np.unique(pos[pos <= anchor_pos])

    def record(self, i: int) -> dict:
        shard, j = self._locate(i)
        raw = shard.read(j)
        token_id, position_id = struct.unpack_from("<2i", raw, 0)
        anchor_flag, flags = raw[8], raw[9]
        hidden = np.frombuffer(raw, "<u2", self.hidden, self._o_hidden)
        kv = np.frombuffer(raw, "<u2",
                           self.n_paired * 2 * self.kv_heads * self.head_dim,
                           self._o_kv).reshape(self.n_paired, 2, self.kv_heads, self.head_dim)
        _, sparse_len = struct.unpack_from("<2i", raw, self._o_sp)
        topk_ids = np.frombuffer(raw, "<i4", self.topk, self._o_tid)
        topk_logits = np.frombuffer(raw, "<u2", self.topk, self._o_tlg)
        (residual,) = struct.unpack_from("<f", raw, self._o_res)
        sparse_raw = np.frombuffer(raw, "<i4", sparse_len, self.fixed_bytes)
        sparse_lists = self.decode_sparse(sparse_raw, self.n_paired)
        rec = {
            "token_id": token_id,
            "position_id": position_id,
            "anchor_flag": bool(anchor_flag),
            "flags": flags,
            "final_hidden": hidden.view(np.float16),
            "kv_pairs": kv.view(np.float16),
            "sparse_tiles": sparse_lists,           # per paired layer, tile ids
            "topk_ids": topk_ids,
            "topk_logits": topk_logits.view(np.float16),
            "residual_mass": residual,
        }
        if self.has_taps:
            rec["taps"] = np.frombuffer(raw, "<u2", 5 * self.hidden, self._o_taps).view(np.float16)
        if self.to_torch:
            for k in ("final_hidden", "kv_pairs", "topk_logits"):
                rec[k] = torch.from_numpy(np.ascontiguousarray(rec[k]))
            rec["topk_ids"] = torch.from_numpy(np.ascontiguousarray(rec["topk_ids"]))
            rec["sparse_tiles"] = [torch.from_numpy(np.ascontiguousarray(s)) for s in sparse_lists]
            if "taps" in rec:
                rec["taps"] = torch.from_numpy(np.ascontiguousarray(rec["taps"]))
        return rec


# --------------------------------------------------------------------------- #
# --verify: regenerate the gen_v1 stream used by uka-dfly2-export-test
# --------------------------------------------------------------------------- #


class _Lcg:
    __slots__ = ("s",)

    def __init__(self, seed: int):
        self.s = seed & 0xFFFFFFFFFFFFFFFF

    def next(self) -> int:
        self.s = (self.s * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        return self.s >> 33


def _gen_expected(g: _Lcg, i: int, r: Dfly2ShardReader) -> dict:
    # Consumption order must match gen_record() in src/dfly2_export_test.cpp:
    # token_id, anchor_flag, hidden, kv, sparse lists, topk_ids, topk_logits,
    # residual.
    e = {
        "token_id": int(g.next() % r.vocab),
        "position_id": i,
        "anchor_flag": bool(g.next() & 1),
        "hidden_bits": np.array([g.next() & 0xFFFF for _ in range(r.hidden)], dtype=np.uint16),
        "kv_bits": np.array(
            [g.next() & 0xFFFF for _ in range(r.n_paired * 2 * r.kv_heads * r.head_dim)],
            dtype=np.uint16),
        "sparse_lists": [],
    }
    for _ in range(r.n_paired):
        cnt = g.next() % 17
        e["sparse_lists"].append(np.array([g.next() % 4096 for _ in range(cnt)], dtype=np.int32))
    e["topk_ids"] = np.array([g.next() % r.vocab for _ in range(r.topk)], dtype=np.int32)
    e["topk_logit_bits"] = np.array([g.next() & 0xFFFF for _ in range(r.topk)], dtype=np.uint16)
    e["residual"] = np.float32(g.next() % 65536) / np.float32(256.0)
    return e


def verify(export_dir: str) -> int:
    d = Path(export_dir)
    manifest = json.loads((d / "dfly2_test_manifest.json").read_text())
    if manifest["gen"] != "lcg31_v1":
        print(f"[FAIL] unknown generator {manifest['gen']!r}")
        return 1
    seed, n_records = int(manifest["seed"]), int(manifest["n_records"])
    r = Dfly2ShardReader(d)
    if len(r) != n_records:
        print(f"[FAIL] record count {len(r)} != manifest {n_records}")
        return 1

    g = _Lcg(seed)
    checks, fails = 0, 0
    for i in range(n_records):
        e = _gen_expected(g, i, r)
        rec = r.record(i)
        ok = (
            rec["token_id"] == e["token_id"]
            and rec["position_id"] == e["position_id"]
            and rec["anchor_flag"] == e["anchor_flag"]
            and np.array_equal(rec["final_hidden"].view(np.uint16), e["hidden_bits"])
            and np.array_equal(rec["kv_pairs"].view(np.uint16).ravel(), e["kv_bits"])
            and np.array_equal(rec["topk_ids"], e["topk_ids"])
            and np.array_equal(rec["topk_logits"].view(np.uint16), e["topk_logit_bits"])
            and np.float32(rec["residual_mass"]) == e["residual"]
            and len(rec["sparse_tiles"]) == len(e["sparse_lists"])
            and all(np.array_equal(a, b) for a, b in zip(rec["sparse_tiles"], e["sparse_lists"]))
        )
        checks += 1
        if not ok:
            fails += 1
            print(f"[FAIL] record {i} mismatch")
    print(f"[{'PASS' if fails == 0 else 'FAIL'}] python verify: {checks - fails}/{checks} records")
    return 1 if fails else 0


def main() -> int:
    args = sys.argv[1:]
    if len(args) >= 2 and args[0] == "--verify":
        return verify(args[1])
    if len(args) >= 2 and args[0] == "--head":
        n = int(args[2]) if len(args) > 2 else 4
        r = Dfly2ShardReader(args[1], to_torch=True)
        print(f"{r.dir}: {len(r)} records, H={r.hidden}, paired={r.paired_layers}, "
              f"kv={r.kv_heads}x{r.head_dim}, topk={r.topk}, vocab={r.vocab}")
        for i in range(min(n, len(r))):
            rec = r.record(i)
            sp = [int(s.numel() if hasattr(s, "numel") else s.size)
                  for s in rec["sparse_tiles"]]
            print(f"  #{i} tok={rec['token_id']} pos={rec['position_id']} "
                  f"anchor={rec['anchor_flag']} sparse_cnt={sp} res={rec['residual_mass']:.4f} "
                  f"top1={int(rec['topk_ids'][0])}")
        return 0
    if len(args) >= 3 and args[0] == "--dump":
        r = Dfly2ShardReader(args[1])
        rec = r.record(int(args[2]))
        for k, v in rec.items():
            if isinstance(v, np.ndarray):
                print(f"  {k}: shape={v.shape} dtype={v.dtype} head={v.ravel()[:6]}")
            elif isinstance(v, list):
                print(f"  {k}: {[s.tolist() for s in v]}")
            else:
                print(f"  {k}: {v}")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
