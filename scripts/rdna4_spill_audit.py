#!/usr/bin/env python3
"""Static ISA / VGPR / spill audit for RDNA4 (gfx1200/gfx1201) HIP kernels.

Pure Python 3 standard library. Reads AMDGPU code objects directly — no
GPU is ever touched and no ROCm tool is required for the default analysis:

  * .o / .a / executables under --build-dir are scanned for embedded
    amdgpu device code (host fat objects carry it inside a
    __CLANG_OFFLOAD_BUNDLE__ blob; ar archives are unpacked member by
    member).
  * The .note "AMDGPU" metadata payload (msgpack, amdhsa.kernels) is
    decoded with a tiny built-in msgpack reader, yielding per-kernel
    VGPR/SGPR counts, spill counts, scratch bytes/lane and LDS bytes/block.
  * If llvm-objdump is on PATH, device ELFs are also disassembled and
    scratch_load / scratch_store instructions are counted per kernel —
    this catches real spill code even when metadata was stripped.
  * With --compile-audit, src/kernels/*.hip are compiled (COMPILE ONLY)
    through hipcc -c -Rpass-analysis=kernel-resource-usage into a temp
    dir; the remark stream and the produced .o are both parsed.

Occupancy is an estimate: waves/SIMD is bounded by the VGPR file, the
SGPR file and (per block) the LDS size. Defaults model gfx1200
(wave32, 512-reg VGPR file per lane-slot, 16 waves/SIMD cap, 64 KiB LDS).
Everything tunable via --arch / --vgpr-warn / --lds-warn.

Usage:
    python3 scripts/rdna4_spill_audit.py                 # audit ./build
    python3 scripts/rdna4_spill_audit.py --build-dir out
    python3 scripts/rdna4_spill_audit.py --compile-audit \
        --src-glob 'src/kernels/*.hip' --arch gfx1200
    python3 scripts/rdna4_spill_audit.py --dry-run
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------- #
# mini msgpack decoder (AMDGPU .note metadata is msgpack)
# --------------------------------------------------------------------------- #


def _msgpack_unpack(buf: bytes, pos: int = 0):
    """Decode one msgpack object; returns (value, new_pos)."""
    if pos >= len(buf):
        raise ValueError("msgpack: truncated")
    b = buf[pos]
    pos += 1
    if b <= 0x7F:  # positive fixint
        return b, pos
    if b >= 0xE0:  # negative fixint
        return b - 0x100, pos
    if 0x80 <= b <= 0x8F:  # fixmap
        return _msgpack_map(buf, pos, b & 0x0F)
    if 0x90 <= b <= 0x9F:  # fixarray
        return _msgpack_array(buf, pos, b & 0x0F)
    if 0xA0 <= b <= 0xBF:  # fixstr
        n = b & 0x1F
        return buf[pos:pos + n].decode("utf-8", "replace"), pos + n
    if b == 0xC0:
        return None, pos
    if b == 0xC2:
        return False, pos
    if b == 0xC3:
        return True, pos
    if b in (0xC4, 0xD9):  # bin8 / str8
        n = buf[pos]
        pos += 1
        return buf[pos:pos + n].decode("utf-8", "replace"), pos + n
    if b in (0xC5, 0xDA):  # bin16 / str16
        n = struct.unpack_from(">H", buf, pos)[0]
        pos += 2
        return buf[pos:pos + n].decode("utf-8", "replace"), pos + n
    if b in (0xC6, 0xDB):  # bin32 / str32
        n = struct.unpack_from(">I", buf, pos)[0]
        pos += 4
        return buf[pos:pos + n].decode("utf-8", "replace"), pos + n
    if b == 0xCA:
        return struct.unpack_from(">f", buf, pos)[0], pos + 4
    if b == 0xCB:
        return struct.unpack_from(">d", buf, pos)[0], pos + 8
    if b == 0xCC:
        return buf[pos], pos + 1
    if b == 0xCD:
        return struct.unpack_from(">H", buf, pos)[0], pos + 2
    if b == 0xCE:
        return struct.unpack_from(">I", buf, pos)[0], pos + 4
    if b == 0xCF:
        return struct.unpack_from(">Q", buf, pos)[0], pos + 8
    if b == 0xD0:
        return struct.unpack_from(">b", buf, pos)[0], pos + 1
    if b == 0xD1:
        return struct.unpack_from(">h", buf, pos)[0], pos + 2
    if b == 0xD2:
        return struct.unpack_from(">i", buf, pos)[0], pos + 4
    if b == 0xD3:
        return struct.unpack_from(">q", buf, pos)[0], pos + 8
    if b in (0xDC, 0x95):
        n = struct.unpack_from(">H", buf, pos)[0] if b == 0xDC else 0
        return _msgpack_array(buf, pos + 2, n)
    if b == 0xDD:
        n = struct.unpack_from(">I", buf, pos)[0]
        return _msgpack_array(buf, pos + 4, n)
    if b == 0xDE:
        n = struct.unpack_from(">H", buf, pos)[0]
        return _msgpack_map(buf, pos + 2, n)
    if b == 0xDF:
        n = struct.unpack_from(">I", buf, pos)[0]
        return _msgpack_map(buf, pos + 4, n)
    if b in (0xC7, 0xC8, 0xC9):  # ext8/16/32 — skip payload, return bytes
        nlen = {0xC7: 1, 0xC8: 2, 0xC9: 4}[b]
        n = int.from_bytes(buf[pos:pos + nlen], "big")
        return buf[pos + nlen:pos + nlen + n], pos + nlen + n
    if b in (0xD4, 0xD5, 0xD6, 0xD7, 0xD8):  # fixext 1/2/4/8/16
        n = {0xD4: 1, 0xD5: 2, 0xD6: 4, 0xD7: 8, 0xD8: 16}[b]
        return buf[pos:pos + n], pos + n
    raise ValueError(f"msgpack: unsupported byte 0x{b:02x} at {pos - 1}")


def _msgpack_map(buf, pos, n):
    out = {}
    for _ in range(n):
        k, pos = _msgpack_unpack(buf, pos)
        v, pos = _msgpack_unpack(buf, pos)
        out[k] = v
    return out, pos


def _msgpack_array(buf, pos, n):
    out = []
    for _ in range(n):
        v, pos = _msgpack_unpack(buf, pos)
        out.append(v)
    return out, pos


def msgpack_loads(buf: bytes):
    val, _ = _msgpack_unpack(buf, 0)
    return val


# --------------------------------------------------------------------------- #
# ELF / note / ar / offload-bundle extraction
# --------------------------------------------------------------------------- #

ELF_MAGIC = b"\x7fELF"
EM_AMDGPU = 224
SHT_NOTE = 7
BUNDLE_MAGIC = b"__CLANG_OFFLOAD_BUNDLE__"
AR_MAGIC = b"!<arch>\n"


def _elf_sections(data: bytes):
    """Yield (name, sh_type, offset, size) for every section of an ELF."""
    if len(data) < 64 or data[:4] != ELF_MAGIC:
        return
    cls = data[4]          # 1 = 32-bit, 2 = 64-bit
    endian = "<" if data[5] == 1 else ">"
    if cls == 2:
        e_shoff = struct.unpack_from(endian + "Q", data, 0x28)[0]
        e_shentsize, e_shnum = struct.unpack_from(endian + "HH", data, 0x3A)
        e_shstrndx = struct.unpack_from(endian + "H", data, 0x3E)[0]
        sh_fmt = endian + "IIQQQQIIQQ"
    else:
        e_shoff = struct.unpack_from(endian + "I", data, 0x20)[0]
        e_shentsize, e_shnum = struct.unpack_from(endian + "HH", data, 0x2E)
        e_shstrndx = struct.unpack_from(endian + "H", data, 0x32)[0]
        sh_fmt = endian + "IIIIIIIIII"
    if e_shoff == 0 or e_shentsize == 0:
        return
    if e_shnum == 0:  # real count in sh[0].sh_size
        e_shnum = struct.unpack_from(endian + "Q", data, e_shoff + 32)[0]
    shdrs = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        if off + struct.calcsize(sh_fmt) > len(data):
            return
        f = struct.unpack_from(sh_fmt, data, off)
        shdrs.append((f[0], f[1], f[4], f[5]))  # name, type, offset, size
    strtab_off = shdrs[e_shstrndx][2] if e_shstrndx < len(shdrs) else 0
    for name_off, sh_type, off, size in shdrs:
        end = data.find(b"\x00", strtab_off + name_off)
        name = data[strtab_off + name_off:end].decode("utf-8", "replace")
        yield name, sh_type, off, size


def _elf_machine(data: bytes) -> int:
    if len(data) < 20 or data[:4] != ELF_MAGIC:
        return -1
    return struct.unpack_from("<H", data, 0x12)[0]


def parse_elf_notes(data: bytes):
    """Return list of (note_name, note_type, desc bytes) from SHT_NOTE."""
    notes = []
    for name, sh_type, off, size in _elf_sections(data):
        if sh_type != SHT_NOTE:
            continue
        p, end = off, off + size
        while p + 12 <= end:
            namesz, descsz, ntype = struct.unpack_from("<III", data, p)
            p += 12
            nname = data[p:p + namesz].rstrip(b"\x00").decode("utf-8", "replace")
            p += (namesz + 3) & ~3
            desc = data[p:p + descsz]
            p += (descsz + 3) & ~3
            notes.append((nname, ntype, desc))
    return notes


def parse_ar(data: bytes):
    """Yield (member_name, member_bytes) from a unix ar archive."""
    if not data.startswith(AR_MAGIC):
        return
    p = 8
    long_names = b""
    while p + 60 <= len(data):
        hdr = data[p:p + 60]
        name = hdr[:16].decode("utf-8", "replace").strip()
        try:
            size = int(hdr[48:58].decode("ascii").strip())
        except ValueError:
            break
        body = data[p + 60:p + 60 + size]
        p += 60 + size + (size & 1)
        if name == "//":
            long_names = body
            continue
        if name.startswith("/") and name[1:].isdigit():
            o = int(name[1:])
            e = long_names.find(b"\n", o)
            name = long_names[o:e].decode("utf-8", "replace").rstrip("/")
        yield name.rstrip("/"), body


def parse_offload_bundle(data: bytes):
    """Yield (triple, blob bytes) for each entry of a clang offload bundle."""
    at = data.find(BUNDLE_MAGIC)
    if at < 0:
        return
    p = at + len(BUNDLE_MAGIC)
    if p + 8 > len(data):
        return
    n = struct.unpack_from("<Q", data, p)[0]
    p += 8
    for _ in range(min(n, 4096)):
        if p + 24 > len(data):
            return
        off, size, tlen = struct.unpack_from("<QQQ", data, p)
        p += 24
        triple = data[p:p + tlen].decode("utf-8", "replace")
        p += tlen
        blob = data[at + off:at + off + size]
        yield triple, blob


def find_amdgpu_elves(data: bytes, depth: int = 0):
    """Return [(label, amdgpu_elf_bytes)] found anywhere inside *data*.

    Handles plain device ELFs, host objects carrying an offload bundle,
    ar archives, and nested combinations.
    """
    if depth > 4 or not data:
        return []
    if data[:4] == ELF_MAGIC and _elf_machine(data) == EM_AMDGPU:
        return [("elf", data)]
    out = []
    for triple, blob in parse_offload_bundle(data) or ():
        if "gfx" in triple or "amdgcn" in triple or "amdgpu" in triple:
            out.append((f"bundle:{triple}", blob))
        else:
            out += find_amdgpu_elves(blob, depth + 1)
    for name, member in parse_ar(data) or ():
        out += [(f"ar:{name}", b)
                for _t, b in find_amdgpu_elves(member, depth + 1)]
    if out:
        return out
    # last resort: embedded raw ELF (e.g. inside a data section)
    if data[:4] == ELF_MAGIC:
        i = 0
        while True:
            i = data.find(ELF_MAGIC, i + 1)
            if i < 0:
                break
            sub = data[i:]
            if _elf_machine(sub) == EM_AMDGPU:
                out.append(("embedded", sub))
    return out


def kernel_meta_from_elf(data: bytes):
    """Decode amdhsa.kernels entries from an AMDGPU ELF's .note section."""
    for nname, _ntype, desc in parse_elf_notes(data):
        if nname != "AMDGPU" or not desc:
            continue
        try:
            meta = msgpack_loads(desc)
        except ValueError:
            continue
        kernels = meta.get("amdhsa.kernels") if isinstance(meta, dict) else None
        if kernels:
            return meta, kernels
    return None, []


# --------------------------------------------------------------------------- #
# llvm-objdump scratch-instruction count (optional enhancement)
# --------------------------------------------------------------------------- #

_DISASM_LABEL = re.compile(r"^[0-9a-f]+\s+<([^>]+)>:")
# insn formats seen across llvm versions:
#   "  0: 48 83 ec 68  subq"                      (addr: hexbytes mnemonic)
#   "  0: s_wait_kmcnt 0x0  // 0000: BFC70000"    (addr: mnemonic // enc)
#   "\ts_wait_kmcnt 0x0      // 0000: BFC70000"   (mnemonic // enc, no addr)
_DISASM_ADDR = re.compile(r"^\s*[0-9a-f]+:\s*(.*)$")
_HEXBYTE = re.compile(r"^(?:[0-9a-f]{2}\s+)+")


def _insn_mnemonic(line: str) -> str:
    if not line[:1].isspace() or line.strip() in ("...", ""):
        return ""
    m = _DISASM_ADDR.match(line)
    if m:
        rest = _HEXBYTE.sub("", m.group(1).strip())
    else:
        rest = line.strip()
    first = rest.split(None, 1)[0] if rest else ""
    return first.split("//")[0] if first else ""


def count_scratch_insns(elf_data: bytes, objdump: str) -> dict:
    """Per-kernel scratch_load/scratch_store instruction counts."""
    try:
        with tempfile.NamedTemporaryFile(suffix=".o", delete=False) as f:
            f.write(elf_data)
            tmp = f.name
        out = subprocess.run([objdump, "-d", tmp], capture_output=True,
                             text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return {}
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass
    counts = {}
    cur = None
    for line in out.stdout.splitlines():
        m = _DISASM_LABEL.match(line)
        if m:
            cur = m.group(1)
            counts.setdefault(cur, 0)
            continue
        mn = _insn_mnemonic(line)
        if mn and cur and mn.startswith(("scratch_load", "scratch_store")):
            counts[cur] += 1
    return counts


# --------------------------------------------------------------------------- #
# hipcc -Rpass-analysis=kernel-resource-usage remark parsing
# --------------------------------------------------------------------------- #

# observed format (ROCm 6/7):
#   file.hip:2:0: Function Name: _Z11test_kernelPfPKfi
#   file.hip:2:0:     TotalSGPRs: 6
#   file.hip:2:0:     VGPRs: 4
#   file.hip:2:0:     ScratchSize [bytes/lane]: 0
#   file.hip:2:0:     Occupancy [waves/SIMD]: 16
#   file.hip:2:0:     SGPRs Spill: 0
#   file.hip:2:0:     VGPRs Spill: 0
#   file.hip:2:0:     LDS Size [bytes/block]: 0
# also tolerated: "... [-Rpass-analysis=kernel-resource-usage]" suffixes,
# and "SGPR: 6"/"VGPR: 4"-style LLVM remark lines.

_RE_FUNC = re.compile(r"Function(?:\s+Name)?\s*[:=]\s*(\S+)")
_RE_KV = re.compile(
    r"(TotalSGPRs|SGPRs?|VGPRs?|AGPRs?|ScratchSize(?:\s*\[bytes/lane\])?|"
    r"Dynamic\s+Stack|Occupancy(?:\s*\[waves/SIMD\])?|SGPRs\s+Spill|"
    r"VGPRs\s+Spill|LDS(?:\s+Size)?(?:\s*\[bytes/block\])?)\s*:\s*([-\w.]+)")


def parse_resource_remarks(text: str) -> dict:
    """Parse hipcc remark output -> {kernel_name: {field: value}}."""
    out = {}
    cur = None
    for line in text.splitlines():
        fm = _RE_FUNC.search(line)
        if fm:
            cur = fm.group(1)
            out.setdefault(cur, {})
            continue
        for k, v in _RE_KV.findall(line):
            if cur is None:
                continue
            key = re.sub(r"\s*\[.*?\]|\s+", "_",
                         k.strip()).strip("_").lower()
            try:
                out[cur][key] = int(v)
            except ValueError:
                out[cur][key] = v
    return out


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #

# kernels worth spotlighting first (matched on demangled name or source file)
KEY_KERNEL_RE = re.compile(
    r"gmoe|moe_|_moe|fused|exl3|gdn|conv|coefficients|qsa|ple|dflash|"
    r"splitk|attn|gemv|gemm|lmh|argmax|vision|hybridspec|mtp|tree|"
    r"project|solve|norm|embed|gather|scatter|hadamard", re.I)

ARCH_LIMITS = {
    # regs/lane-slot per SIMD, LDS bytes per CU, max waves/SIMD
    "gfx1200": dict(vgpr_file=512, sgpr_file=512, lds=64 * 1024, max_waves=16),
    "gfx1201": dict(vgpr_file=512, sgpr_file=512, lds=64 * 1024, max_waves=16),
    "gfx1150": dict(vgpr_file=512, sgpr_file=512, lds=64 * 1024, max_waves=16),
    "gfx1151": dict(vgpr_file=512, sgpr_file=512, lds=64 * 1024, max_waves=16),
}


@dataclass
class KernelStat:
    name: str                # mangled kernel name
    source: str = ""         # object / source file it came from
    vgprs: int = -1
    sgprs: int = -1
    agprs: int = -1
    scratch_b_lane: int = -1  # private_segment_fixed_size
    sgpr_spill: int = -1
    vgpr_spill: int = -1
    lds: int = -1             # group_segment_fixed_size bytes/block
    wavefront: int = 32
    max_wg: int = -1
    dynamic_stack: bool = False
    occupancy_simd: int = -1  # measured (remarks) or -1
    scratch_insns: int = 0    # disassembled scratch ld/st count
    warnings: list = field(default_factory=list)

    @property
    def has_spill(self):
        return (self.scratch_b_lane > 0 or self.sgpr_spill > 0
                or self.vgpr_spill > 0 or self.scratch_insns > 0)


def stat_from_meta(k: dict, source: str) -> KernelStat:
    return KernelStat(
        name=k.get(".name", k.get(".symbol", "?")),
        source=source,
        vgprs=k.get(".vgpr_count", -1),
        sgprs=k.get(".sgpr_count", -1),
        agprs=k.get(".agpr_count", -1),
        scratch_b_lane=k.get(".private_segment_fixed_size", -1),
        sgpr_spill=k.get(".sgpr_spill_count", -1),
        vgpr_spill=k.get(".vgpr_spill_count", -1),
        lds=k.get(".group_segment_fixed_size", -1),
        wavefront=k.get(".wavefront_size", 32),
        max_wg=k.get(".max_flat_workgroup_size", -1),
        dynamic_stack=bool(k.get(".uses_dynamic_stack", False)),
    )


def align_up(v: int, a: int) -> int:
    return -(-v // a) * a


def occupancy_estimate(s: KernelStat, lim: dict) -> int:
    """Approximate waves/SIMD from register file pressure (cap = max_waves)."""
    if s.vgprs <= 0:
        return -1
    vf = lim["vgpr_file"]  # regs per lane slot
    waves_v = vf // align_up(s.vgprs, 8) if s.vgprs else lim["max_waves"]
    waves_s = lim["max_waves"]
    if s.sgprs > 0:
        waves_s = lim["sgpr_file"] // align_up(s.sgprs, 16)
    return max(1, min(lim["max_waves"], waves_v, waves_s))


def apply_warnings(s: KernelStat, vgpr_warn: int, vgpr_crit: int,
                   lds_warn: int, lim: dict, occ: int):
    if s.has_spill:
        s.warnings.append(
            f"SPILL scratch={s.scratch_b_lane}B/lane "
            f"vgpr_spill={s.vgpr_spill} sgpr_spill={s.sgpr_spill} "
            f"scratch_insns={s.scratch_insns}")
    if s.dynamic_stack:
        s.warnings.append("DYNAMIC-STACK")
    if s.vgprs >= vgpr_crit:
        s.warnings.append(f"VGPR-CRITICAL {s.vgprs} (>={vgpr_crit})")
    elif s.vgprs >= vgpr_warn:
        s.warnings.append(f"VGPR-HIGH {s.vgprs} (>={vgpr_warn})")
    if s.lds >= lds_warn:
        s.warnings.append(f"LDS-HIGH {s.lds}B (>={lds_warn}B)")
    if 0 < occ <= 2 and not s.has_spill:
        s.warnings.append(f"LOW-OCC {occ} waves/SIMD")


# --------------------------------------------------------------------------- #
# collection drivers
# --------------------------------------------------------------------------- #

def scan_path(path: Path, objdump: str | None, stats: dict,
              errors: list) -> int:
    """Scan one file (any format) for amdgpu kernels; returns #found."""
    try:
        data = path.read_bytes()
    except OSError as e:
        errors.append(f"{path}: {e}")
        return 0
    n = 0
    for label, elf in find_amdgpu_elves(data):
        meta, kernels = kernel_meta_from_elf(elf)
        scr = count_scratch_insns(elf, objdump) if objdump else {}
        for k in kernels:
            s = stat_from_meta(k, f"{path.name}#{label}")
            s.scratch_insns = scr.get(s.name, 0)
            prev = stats.get(s.name)
            if prev is None:
                stats[s.name] = s
            else:  # merge meta-only fields into existing (e.g. remark) stat
                prev.scratch_insns = s.scratch_insns
                for f in ("agprs", "sgpr_spill", "vgpr_spill", "wavefront",
                          "max_wg"):
                    if getattr(prev, f) < 0:
                        setattr(prev, f, getattr(s, f))
                prev.dynamic_stack = prev.dynamic_stack or s.dynamic_stack
            n += 1
    return n


def collect_build_dir(build: Path, objdump: str | None, stats: dict,
                      errors: list, verbose: bool) -> int:
    n = 0
    for p in sorted(build.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix in (".o", ".a", ".so"):
            hits = scan_path(p, objdump, stats, errors)
        else:  # maybe an executable / object without extension
            try:
                magic = p.read_bytes()[:8]
            except OSError:
                continue
            hits = (scan_path(p, objdump, stats, errors)
                    if magic[:4] == ELF_MAGIC or magic == AR_MAGIC else 0)
        if hits and verbose:
            print(f"  {p.relative_to(build)}: {hits} kernel(s)")
        n += hits
    return n


def compile_audit(srcs: list, hipcc: str, arch: str, extra: list,
                  workdir: Path, objdump: str | None, stats: dict,
                  errors: list) -> int:
    n = 0
    for src in srcs:
        out = workdir / (Path(src).stem + ".o")
        cmd = [hipcc, f"--offload-arch={arch}", "-O3", "-c", src,
               "-o", str(out), "-Rpass-analysis=kernel-resource-usage"]
        cmd += extra
        r = subprocess.run(cmd, capture_output=True, text=True)
        remarks = parse_resource_remarks(r.stderr)
        if r.returncode != 0:
            errors.append(f"{src}: hipcc failed "
                          f"({r.stderr.splitlines()[-1] if r.stderr else '?'})")
        for name, kv in remarks.items():
            s = stats.get(name) or KernelStat(name=name)
            s.source = Path(src).name
            s.sgprs = kv.get("totalsgprs", kv.get("sgpr", s.sgprs))
            s.vgprs = kv.get("vgprs", kv.get("vgpr", s.vgprs))
            s.agprs = kv.get("agprs", kv.get("agpr", s.agprs))
            s.scratch_b_lane = kv.get("scratchsize", s.scratch_b_lane)
            s.sgpr_spill = kv.get("sgprs_spill", s.sgpr_spill)
            s.vgpr_spill = kv.get("vgprs_spill", s.vgpr_spill)
            s.lds = kv.get("lds_size", kv.get("lds", s.lds))
            s.occupancy_simd = kv.get("occupancy", s.occupancy_simd)
            s.dynamic_stack = str(kv.get("dynamic_stack",
                             s.dynamic_stack)).lower() == "true"
            stats[name] = s
            n += 1
        if out.exists():
            scan_path(out, objdump, stats, errors)
    return n


# --------------------------------------------------------------------------- #
# demangle + reporting
# --------------------------------------------------------------------------- #

def demangle_all(names, errors):
    tool = shutil.which("c++filt")
    if not tool or not names:
        return {n: n for n in names}
    try:
        r = subprocess.run([tool, *names], capture_output=True,
                           text=True, timeout=30)
        outs = r.stdout.splitlines()
        if len(outs) == len(names):
            return dict(zip(names, outs))
    except (OSError, subprocess.TimeoutExpired) as e:
        errors.append(f"c++filt: {e}")
    return {n: n for n in names}


def fmt(v, suffix=""):
    return "-" if v is None or v < 0 else f"{v}{suffix}"


def build_report(stats: dict, args) -> dict:
    lim = ARCH_LIMITS.get(args.arch, ARCH_LIMITS["gfx1200"])
    rows = []
    for s in stats.values():
        s.warnings = []
        occ = s.occupancy_simd
        if occ < 0:
            occ = occupancy_estimate(s, lim)
        apply_warnings(s, args.vgpr_warn, args.vgpr_crit, args.lds_warn,
                       lim, occ)
        rows.append((s, occ))
    rows.sort(key=lambda t: (
        0 if t[0].has_spill else 1,
        -(t[0].vgprs if t[0].vgprs > 0 else 0),
        -(t[0].lds if t[0].lds > 0 else 0),
        t[0].name))
    return {"rows": rows, "limits": lim}


def print_table(rows, dem, key_only, title):
    print(f"\n== {title} ==")
    hdr = (f"{'KERNEL':44} {'VGPR':>5} {'SGPR':>5} {'AGPR':>5} "
           f"{'SCR/lane':>9} {'SPILLs':>6} {'LDS':>7} {'OCC':>4} "
           f"{'SCR-INSN':>8}  FLAGS")
    print(hdr)
    print("-" * len(hdr))
    shown = 0
    for s, occ in rows:
        short = dem.get(s.name, s.name)
        if len(short) > 44:
            short = short[:41] + "..."
        is_key = bool(KEY_KERNEL_RE.search(dem.get(s.name, s.name))
                      or KEY_KERNEL_RE.search(s.source))
        if key_only and not is_key:
            continue
        spills = fmt(max(s.sgpr_spill, 0) + max(s.vgpr_spill, 0))
        print(f"{short:44} {fmt(s.vgprs):>5} {fmt(s.sgprs):>5} "
              f"{fmt(s.agprs):>5} {fmt(s.scratch_b_lane):>9} {spills:>6} "
              f"{fmt(s.lds):>7} {fmt(occ):>4} {s.scratch_insns:>8}  "
              f"{'; '.join(s.warnings)}")
        shown += 1
    if not shown:
        print("  (no kernels matched)")


def report_to_json(rows, dem, lim, args):
    return {
        "arch": args.arch, "limits": lim, "build_dir": args.build_dir,
        "kernels": [{
            "name": s.name, "demangled": dem.get(s.name, s.name),
            "source": s.source,
            "vgprs": s.vgprs, "sgprs": s.sgprs, "agprs": s.agprs,
            "scratch_bytes_per_lane": s.scratch_b_lane,
            "sgpr_spill_count": s.sgpr_spill,
            "vgpr_spill_count": s.vgpr_spill,
            "scratch_insns": s.scratch_insns,
            "lds_bytes": s.lds, "wavefront": s.wavefront,
            "max_flat_workgroup": s.max_wg,
            "dynamic_stack": s.dynamic_stack,
            "occupancy_waves_per_simd": occ,
            "spill": s.has_spill, "warnings": s.warnings,
        } for s, occ in rows],
    }


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Static RDNA4 ISA/VGPR/spill audit of HIP kernels "
                    "(CPU-only; never executes device code).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    ap.add_argument("--build-dir", default="build",
                    help="directory to scan for .o/.a/binaries (default: build)")
    ap.add_argument("--obj", action="append", default=[],
                    help="extra file to scan (repeatable)")
    ap.add_argument("--compile-audit", action="store_true",
                    help="compile src HIP kernels with hipcc "
                         "-Rpass-analysis=kernel-resource-usage "
                         "(compile only, no device execution)")
    ap.add_argument("--src-glob", default="src/kernels/*.hip",
                    help="sources for --compile-audit")
    ap.add_argument("--hipcc", default="hipcc")
    ap.add_argument("--compile-arg", action="append", default=[],
                    help="extra hipcc args (repeatable)")
    ap.add_argument("--arch", default="gfx1200")
    ap.add_argument("--out", default="spill_report.json")
    ap.add_argument("--all", action="store_true",
                    help="show non-key kernels too")
    ap.add_argument("--no-llvm", action="store_true",
                    help="skip llvm-objdump scratch-instruction pass")
    ap.add_argument("--llvm-objdump", default=None)
    ap.add_argument("--vgpr-warn", type=int, default=128)
    ap.add_argument("--vgpr-crit", type=int, default=192)
    ap.add_argument("--lds-warn", type=int, default=48 * 1024)
    ap.add_argument("--dry-run", action="store_true",
                    help="show what would be scanned/compiled, do nothing")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    stats: dict[str, KernelStat] = {}
    errors: list[str] = []
    srcs = sorted(glob.glob(args.src_glob))
    build = Path(args.build_dir)
    objdump = (None if args.no_llvm
               else (args.llvm_objdump or shutil.which("llvm-objdump")))

    if args.dry_run:
        print(f"build-dir : {build} "
              f"({'exists' if build.is_dir() else 'MISSING'})")
        print(f"objdump   : {objdump or 'disabled/not found'}")
        print(f"compile   : {args.compile_audit} "
              f"({len(srcs)} source(s) via {args.hipcc} "
              f"--offload-arch={args.arch})")
        print(f"extra objs: {args.obj or 'none'}")
        print(f"out       : {args.out}")
        return 0

    n_obj = 0
    if build.is_dir():
        n_obj = collect_build_dir(build, objdump, stats, errors,
                                  args.verbose)
    elif not args.compile_audit and not args.obj:
        errors.append(f"build dir {build} not found; "
                      f"nothing to audit (try --compile-audit)")
    for o in args.obj:
        n_obj += scan_path(Path(o), objdump, stats, errors)

    n_cmp = 0
    if args.compile_audit:
        workdir = Path(".spill-audit-tmp")
        workdir.mkdir(exist_ok=True)
        try:
            n_cmp = compile_audit(srcs, args.hipcc, args.arch,
                                  ["-Iinclude", "-Isrc", *args.compile_arg],
                                  workdir, objdump, stats, errors)
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    print(f"scanned {n_obj} object kernel record(s), "
          f"{n_cmp} compile-remark kernel record(s); "
          f"{len(stats)} unique kernel(s)")

    rep = build_report(stats, args)
    rows, lim = rep["rows"], rep["limits"]
    dem = demangle_all([s.name for s, _ in rows], errors)

    print_table(rows, dem, key_only=not args.all,
                title=f"KEY KERNELS ({args.arch})" if not args.all
                else f"ALL KERNELS ({args.arch})")
    if not args.all:
        n_other = sum(1 for s, _ in rows
                      if not (KEY_KERNEL_RE.search(dem.get(s.name, s.name))
                              or KEY_KERNEL_RE.search(s.source)))
        if n_other:
            print(f"  ... {n_other} non-key kernel(s) hidden; pass --all")

    warn_rows = [(s, occ) for s, occ in rows if s.warnings]
    if warn_rows:
        print("\n== WARNINGS ==")
        for s, occ in warn_rows:
            print(f"  {dem.get(s.name, s.name)}: {'; '.join(s.warnings)}")

    payload = report_to_json(rows, dem, lim, args)
    Path(args.out).write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {args.out} ({len(rows)} kernels)")

    for e in errors:
        print(f"warning: {e}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
