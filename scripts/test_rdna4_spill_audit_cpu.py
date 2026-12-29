#!/usr/bin/env python3
"""CPU test for scripts/rdna4_spill_audit.py.

Standard library only; no GPU, no ROCm required. The audit script is
driven both as an imported module (parser unit tests) and as a
subprocess (--help / --dry-run / end-to-end scan). All fixtures are
synthesised in Python:

  * make_amdgpu_elf()  minimal ELF64 + .note section holding msgpack
                       amdhsa.kernels metadata
  * make_ar()          unix ar archive wrapping such an ELF
  * make_bundle()      __CLANG_OFFLOAD_BUNDLE__ blob wrapping it again
  * MOCK_HIPCC         fake compiler emitting -Rpass-analysis remarks
  * MOCK_OBJDUMP       fake llvm-objdump emitting ROCm-style disasm
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
AUDIT = SCRIPTS / "rdna4_spill_audit.py"
sys.path.insert(0, str(SCRIPTS))
import rdna4_spill_audit as audit  # noqa: E402

PASS_COUNT = 0
FAIL_COUNT = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS_COUNT, FAIL_COUNT
    if cond:
        PASS_COUNT += 1
        print(f"  PASS {name}")
    else:
        FAIL_COUNT += 1
        print(f"  FAIL {name}  {detail[:300]}")


# --------------------------------------------------------------------------- #
# fixture builders
# --------------------------------------------------------------------------- #


def mp(obj) -> bytes:
    """Tiny msgpack encoder (subset matching the decoder under test)."""
    if obj is None:
        return b"\xc0"
    if obj is True:
        return b"\xc3"
    if obj is False:
        return b"\xc2"
    if isinstance(obj, int):
        if 0 <= obj <= 0x7F:
            return bytes([obj])
        if obj < 0 and obj >= -32:
            return bytes([0x100 + obj])
        if 0 <= obj <= 0xFF:
            return b"\xcc" + struct.pack(">B", obj)
        if 0 <= obj <= 0xFFFF:
            return b"\xcd" + struct.pack(">H", obj)
        return b"\xcf" + struct.pack(">Q", obj)
    if isinstance(obj, str):
        b = obj.encode()
        n = len(b)
        if n < 32:
            return bytes([0xA0 | n]) + b
        if n < 256:
            return b"\xd9" + struct.pack(">B", n) + b
        return b"\xda" + struct.pack(">H", n) + b
    if isinstance(obj, (list, tuple)):
        n = len(obj)
        hdr = bytes([0x90 | n]) if n < 16 else b"\xdc" + struct.pack(">H", n)
        return hdr + b"".join(mp(x) for x in obj)
    if isinstance(obj, dict):
        n = len(obj)
        hdr = bytes([0x80 | n]) if n < 16 else b"\xde" + struct.pack(">H", n)
        return hdr + b"".join(mp(k) + mp(v) for k, v in obj.items())
    raise TypeError(type(obj))


def make_amdgpu_elf(kernels: list) -> bytes:
    meta = {"amdhsa.kernels": kernels,
            "amdhsa.target": "amdgcn-amd-amdhsa-unknown-gfx1200",
            "amdhsa.version": [1, 2]}
    desc = mp(meta)
    name = b"AMDGPU\x00"
    note = struct.pack("<III", len(name), len(desc), 0x0A) + name
    note += b"\x00" * (-len(name) % 4)
    note += desc + b"\x00" * (-len(desc) % 4)
    shstr = b"\x00.note\x00.shstrtab\x00"
    off_note = 64
    off_shstr = off_note + len(note)
    off_shdr = off_shstr + len(shstr)
    ehdr = struct.pack(
        "<16sHHIQQQIHHHHHH",
        b"\x7fELF\x02\x01\x01\x40\x04" + b"\x00" * 7,
        3, 224, 1, 0, 0, off_shdr, 0, 64, 0, 0, 64, 3, 2)
    sh = struct.Struct("<IIQQQQIIQQ")
    return (ehdr + note + shstr
            + b"\x00" * 64
            + sh.pack(1, 7, 0, 0, off_note, len(note), 0, 0, 4, 0)
            + sh.pack(7, 3, 0, 0, off_shstr, len(shstr), 0, 0, 1, 0))


def make_ar(member_name: str, payload: bytes) -> bytes:
    hdr = (member_name.ljust(16) + "0".ljust(12) + "0".ljust(6)
           + "0".ljust(6) + "100644".ljust(8)
           + str(len(payload)).ljust(10) + "\x60\n")
    out = b"!<arch>\n" + hdr.encode() + payload
    if len(payload) & 1:
        out += b"\n"
    return out


def make_bundle(triple: str, payload: bytes) -> bytes:
    t = triple.encode()
    magic = b"__CLANG_OFFLOAD_BUNDLE__"
    off = len(magic) + 8 + 24 + len(t)
    return magic + struct.pack("<Q", 1) + struct.pack(
        "<QQQ", off, len(payload), len(t)) + t + payload


KERNELS_META = [
    {".name": "_Z16moe_spill_kernelPfPKfi", ".symbol": "_Z16moe_spill_kernelPfPKfi.kd",
     ".vgpr_count": 96, ".sgpr_count": 40, ".agpr_count": 0,
     ".private_segment_fixed_size": 528, ".sgpr_spill_count": 0,
     ".vgpr_spill_count": 2, ".group_segment_fixed_size": 4096,
     ".wavefront_size": 32, ".max_flat_workgroup_size": 256,
     ".uses_dynamic_stack": False},
    {".name": "_Z13gdn_hot_kernelv", ".symbol": "_Z13gdn_hot_kernelv.kd",
     ".vgpr_count": 248, ".sgpr_count": 60, ".agpr_count": 0,
     ".private_segment_fixed_size": 0, ".sgpr_spill_count": 0,
     ".vgpr_spill_count": 0, ".group_segment_fixed_size": 8192,
     ".wavefront_size": 32, ".max_flat_workgroup_size": 512,
     ".uses_dynamic_stack": False},
    {".name": "_Z12tiny_kernelf", ".symbol": "_Z12tiny_kernelf.kd",
     ".vgpr_count": 8, ".sgpr_count": 12, ".agpr_count": 0,
     ".private_segment_fixed_size": 0, ".sgpr_spill_count": 0,
     ".vgpr_spill_count": 0, ".group_segment_fixed_size": 0,
     ".wavefront_size": 32, ".max_flat_workgroup_size": 1024,
     ".uses_dynamic_stack": False},
]

# real-format remark stream (ROCm 7 clang)
REMARKS = """\
gemv_q.hip:10:0: Function Name: _Z16moe_gemm_kernelPfPKfi
gemv_q.hip:10:0:     TotalSGPRs: 42
gemv_q.hip:10:0:     VGPRs: 130
gemv_q.hip:10:0:     ScratchSize [bytes/lane]: 64
gemv_q.hip:10:0:     Dynamic Stack: False
gemv_q.hip:10:0:     Occupancy [waves/SIMD]: 3
gemv_q.hip:10:0:     SGPRs Spill: 0
gemv_q.hip:10:0:     VGPRs Spill: 1
gemv_q.hip:10:0:     LDS Size [bytes/block]: 32768
gemv_q.hip:44:0: Function Name: _Z9fused_tinyv
gemv_q.hip:44:0:     TotalSGPRs: 8
gemv_q.hip:44:0:     VGPRs: 12
gemv_q.hip:44:0:     ScratchSize [bytes/lane]: 0
gemv_q.hip:44:0:     Dynamic Stack: False
gemv_q.hip:44:0:     Occupancy [waves/SIMD]: 16
gemv_q.hip:44:0:     SGPRs Spill: 0
gemv_q.hip:44:0:     VGPRs Spill: 0
gemv_q.hip:44:0:     LDS Size [bytes/block]: 0
"""

DISASM_OUT = """\
x.o:\tfile format elf64-amdgpu
\t.amdgcn_target "amdgpu-amd-amdhsa-unknown-gfx1200"

Disassembly of section .text:

0000000000001b00 <_Z16moe_gemm_kernelPfPKfi>:
\ts_clause 0x2                                               // 000000001B00: BF850002
\tscratch_load_b32 v5, v4, 0x10                              // 000000001B04: 1E040510
\ts_wait_kmcnt 0x0                                           // 000000001B0C: BFC70000
\tscratch_store_b32 v4, v5, 0x20                             // 000000001B10: 1E042020
\ts_endpgm                                                   // 000000001B14: BF810000

0000000000002b00 <_Z9fused_tinyv>:
\ts_wait_kmcnt 0x0                                           // 000000002B00: BFC70000
\ts_endpgm                                                   // 000000002B04: BF810000
"""

MOCK_HIPCC = r'''#!/usr/bin/env python3
import sys
out = next((sys.argv[i + 1] for i, a in enumerate(sys.argv)
            if a == "-o" and i + 1 < len(sys.argv)), None)
src = next((a for a in sys.argv[1:] if a.endswith(".hip")), "k.hip")
elf_src = next((a.split("=", 1)[1] for a in sys.argv
                if a.startswith("--elf-src=")), None)
if out and elf_src:
    open(out, "wb").write(open(elf_src, "rb").read())
sys.stderr.write(src + ":1:0: Function Name: _Z16moe_gemm_kernelPfPKfi\n"
                 + src + ":1:0:     TotalSGPRs: 42\n"
                 + src + ":1:0:     VGPRs: 130\n"
                 + src + ":1:0:     ScratchSize [bytes/lane]: 64\n"
                 + src + ":1:0:     Occupancy [waves/SIMD]: 3\n"
                 + src + ":1:0:     SGPRs Spill: 0\n"
                 + src + ":1:0:     VGPRs Spill: 1\n"
                 + src + ":1:0:     LDS Size [bytes/block]: 32768\n")
sys.exit(0)
'''

MOCK_OBJDUMP = r'''#!/usr/bin/env python3
import os, sys
sys.stdout.write(os.environ["MOCK_DISASM"])
sys.exit(0)
'''


# --------------------------------------------------------------------------- #
# tests
# --------------------------------------------------------------------------- #


def run_audit(*argv, env_extra=None) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env.pop("MOCK_DISASM", None)
    if env_extra:
        env.update(env_extra)
    return subprocess.run([sys.executable, str(AUDIT), *argv],
                          capture_output=True, text=True, env=env)


def test_msgpack_and_elf(tmp: Path) -> None:
    print("== test 1: msgpack decode + ELF .note metadata ==")
    elf = make_amdgpu_elf(KERNELS_META)
    meta, kernels = audit.kernel_meta_from_elf(elf)
    check("meta dict", isinstance(meta, dict))
    check("3 kernels", len(kernels) == 3, str(len(kernels)))
    s = audit.stat_from_meta(kernels[0], "test.o")
    check("vgprs", s.vgprs == 96, str(s.vgprs))
    check("scratch", s.scratch_b_lane == 528, str(s.scratch_b_lane))
    check("vgpr_spill", s.vgpr_spill == 2)
    check("lds", s.lds == 4096, str(s.lds))
    check("has_spill", s.has_spill)
    check("register_spill", s.register_spill)
    check("scratch+spill both", s.scratch_private)
    check("target", meta["amdhsa.target"].endswith("gfx1200"))
    # scratch-only kernel: local array, NOT register pressure
    sa = audit.stat_from_meta(
        {".name": "_Z8arr_onlyf", ".vgpr_count": 30, ".sgpr_count": 20,
         ".private_segment_fixed_size": 272, ".vgpr_spill_count": 0,
         ".sgpr_spill_count": 0, ".group_segment_fixed_size": 0,
         ".wavefront_size": 32}, "t.o")
    check("arr not register_spill", not sa.register_spill)
    check("arr is scratch_private", sa.scratch_private)
    audit.apply_warnings(sa, 128, 192, 48 * 1024,
                         audit.ARCH_LIMITS["gfx1200"], 8)
    check("arr warns SCRATCH-PRIVATE",
          any("SCRATCH-PRIVATE" in w for w in sa.warnings), str(sa.warnings))
    check("arr no SPILL warn",
          not any(w.startswith("SPILL") for w in sa.warnings))
    # register-spill-only kernel: no scratch at all
    sr = audit.stat_from_meta(
        {".name": "_Z10spill_onlyf", ".vgpr_count": 250, ".sgpr_count": 90,
         ".private_segment_fixed_size": 0, ".vgpr_spill_count": 0,
         ".sgpr_spill_count": 17, ".group_segment_fixed_size": 0,
         ".wavefront_size": 32}, "t.o")
    check("spill_only register_spill", sr.register_spill)
    check("spill_only not scratch", not sr.scratch_private)
    audit.apply_warnings(sr, 128, 192, 48 * 1024,
                         audit.ARCH_LIMITS["gfx1200"], 1)
    check("spill_only warns SPILL",
          any(w.startswith("SPILL") for w in sr.warnings), str(sr.warnings))


def test_containers(tmp: Path) -> None:
    print("== test 2: ar archive + offload bundle + nested ==")
    elf = make_amdgpu_elf(KERNELS_META)
    ar = make_ar("exl3.o/", elf)
    bundle = make_bundle("hip-amdgcn-amd-amdhsa--gfx1200", elf)
    nested = make_bundle("hipv4-x86_64--", ar)
    check("plain elf", len(audit.find_amdgpu_elves(elf)) == 1)
    found = audit.find_amdgpu_elves(ar)
    check("ar member", len(found) == 1 and "ar:exl3.o" in found[0][0],
          str(found))
    found = audit.find_amdgpu_elves(bundle)
    check("bundle triple", len(found) == 1 and "gfx1200" in found[0][0],
          str(found))
    found = audit.find_amdgpu_elves(nested)
    check("nested x86->ar->elf", len(found) == 1, str(found))
    # host-elf style: bundle bytes embedded in an x86 ELF .rodata
    host_elf = (struct.pack(
        "<16sHHIQQQIHHHHHH",
        b"\x7fELF\x02\x01\x01\x00\x00" + b"\x00" * 7,
        2, 62, 1, 0, 0, 0, 0, 64, 0, 0, 64, 0, 0)
        + b"\x00" * (4096 - 64) + bundle)
    found = audit.find_amdgpu_elves(host_elf)
    check("embedded in host elf", len(found) == 1, str(found))
    # A linked HIP executable can carry a bundle per translation unit.
    # A later image of the same kernel can spill on only one target.
    clean = make_amdgpu_elf([dict(KERNELS_META[0], **{
        ".vgpr_spill_count": 0, ".private_segment_fixed_size": 0})])
    first = make_bundle("hip-amdgcn-amd-amdhsa--gfx1201", clean)
    linked = host_elf[:-len(bundle)] + first + bytes(127) + bundle
    found = audit.find_amdgpu_elves(linked)
    check("all linked bundles", [blob for _, blob in found] == [clean, elf])
    for index, data in enumerate((linked, bundle + first)):
        path = tmp / f"dual-{index}"
        path.write_bytes(data)
        stats, errors = {}, []
        n = audit.scan_path(path, None, stats, errors)
        check("all kernels counted", not errors and n == len(KERNELS_META) + 1)
        stat = stats[KERNELS_META[0][".name"]]
        check("target-specific spill visible",
              stat.vgpr_spill == 2 and stat.scratch_b_lane == 528)
    wrapped = make_bundle("hipv4-x86_64--", linked)
    for data in (wrapped, make_ar("linked.o/", linked)):
        found = audit.find_amdgpu_elves(data)
        check("nested payloads visited once", [blob for _, blob in found] == [clean, elf])
    malformed = audit.BUNDLE_MAGIC + struct.pack("<QQQQ", 1, 17, 2**60, 9) + b"gfx-bogus"
    check("truncated payload rejected", not audit.find_amdgpu_elves(first[:-1]))
    found = audit.find_amdgpu_elves(malformed + bundle)
    check("resume after invalid length", [blob for _, blob in found] == [elf])


def test_remarks() -> None:
    print("== test 3: -Rpass-analysis remark parser ==")
    r = audit.parse_resource_remarks(REMARKS)
    check("2 kernels", len(r) == 2, str(r))
    k = r["_Z16moe_gemm_kernelPfPKfi"]
    check("sgprs", k["totalsgprs"] == 42)
    check("vgprs", k["vgprs"] == 130)
    check("scratch", k["scratchsize"] == 64)
    check("occ", k["occupancy"] == 3)
    check("vgpr spill", k["vgprs_spill"] == 1)
    check("lds", k["lds_size"] == 32768)
    check("second kernel", r["_Z9fused_tinyv"]["vgprs"] == 12)


def test_disasm(tmp: Path) -> None:
    print("== test 4: disasm mnemonic + scratch counting ==")
    check("rocm fmt", audit._insn_mnemonic(
        "\tscratch_load_b32 v5, v4, 0x10   // 00: 1E04") == "scratch_load_b32")
    check("x86 fmt", audit._insn_mnemonic(
        "   4: 48 89 74 24 48\tmovq\t%rsi, 0x48(%rsp)") == "movq")
    check("addr fmt", audit._insn_mnemonic(
        "  1b04: scratch_store_b32 v4, v5, 0x20") == "scratch_store_b32")
    check("blank", audit._insn_mnemonic("   ...") == "")
    tool = shutil_which_mock(tmp / "bin")
    os.environ["MOCK_DISASM"] = DISASM_OUT
    try:
        counts = audit.count_scratch_insns(b"elf", str(tool))
    finally:
        del os.environ["MOCK_DISASM"]
    check("spill kernel 2 insns",
          counts.get("_Z16moe_gemm_kernelPfPKfi") == 2, str(counts))
    check("clean kernel 0", counts.get("_Z9fused_tinyv") == 0)


def shutil_which_mock(bindir: Path) -> Path:
    bindir.mkdir(parents=True, exist_ok=True)
    p = bindir / "llvm-objdump"
    p.write_text(MOCK_OBJDUMP)
    p.chmod(0o755)
    return p


def test_end_to_end(tmp: Path) -> None:
    print("== test 5: end-to-end scan of mock build dir ==")
    build = tmp / "build"
    build.mkdir()
    elf = make_amdgpu_elf(KERNELS_META[:2])
    (build / "exl3_ops.o").write_bytes(make_bundle(
        "hip-amdgcn-amd-amdhsa--gfx1200", elf))
    (build / "libuka.a").write_bytes(make_ar("moe.o/", elf))
    # non-key source: its own object, single non-key kernel
    (build / "misc.o").write_bytes(make_amdgpu_elf(KERNELS_META[2:]))
    objdump = shutil_which_mock(tmp / "bin")
    out_json = tmp / "spill_report.json"
    p = run_audit("--build-dir", str(build), "--out", str(out_json),
                  "--all", "--llvm-objdump", str(objdump),
                  env_extra={"MOCK_DISASM": DISASM_OUT})
    check("rc==0", p.returncode == 0, p.stderr[-400:])
    check("unique count", "3 unique kernel(s)" in p.stdout, p.stdout[-400:])
    check("table header", "KERNEL" in p.stdout and "VGPR" in p.stdout)
    check("spill warning row", "SPILL" in p.stdout, p.stdout[-800:])
    rep = json.loads(out_json.read_text())
    by_name = {k["name"]: k for k in rep["kernels"]}
    check("json 3 kernels", len(by_name) == 3)
    check("no AGPR col on gfx1200", "AGPR" not in p.stdout)
    check("json drops agprs", "agprs" not in by_name["_Z12tiny_kernelf"])
    sp = by_name["_Z16moe_spill_kernelPfPKfi"]
    check("json spill flag", sp["spill"] is True)
    check("json register_spill", sp["register_spill"] is True)
    check("json scratch_private", sp["scratch_private"] is True)
    check("json scratch", sp["scratch_bytes_per_lane"] == 528)
    check("json vgpr_spill", sp["vgpr_spill_count"] == 2)
    hot = by_name["_Z13gdn_hot_kernelv"]
    check("vgpr-crit warning",
          any("VGPR-CRITICAL" in w for w in hot["warnings"]), str(hot))
    check("spill first in sort",
          rep["kernels"][0]["name"] == "_Z16moe_spill_kernelPfPKfi")
    # key-only view must keep moe/gdn but drop tiny_kernel
    p2 = run_audit("--build-dir", str(build), "--out", str(tmp / "k.json"),
                   "--llvm-objdump", str(objdump),
                   env_extra={"MOCK_DISASM": DISASM_OUT})
    check("key filter drops tiny",
          "tiny_kernel" not in p2.stdout, p2.stdout[-800:])
    check("hidden count shown", "non-key kernel(s) hidden" in p2.stdout)


def test_compile_audit_mock(tmp: Path) -> None:
    print("== test 6: --compile-audit with mock hipcc ==")
    bindir = tmp / "cbin"
    bindir.mkdir()
    hipcc = bindir / "hipcc"
    hipcc.write_text(MOCK_HIPCC)
    hipcc.chmod(0o755)
    objdump = shutil_which_mock(tmp / "obin")
    elf = tmp / "dev.o"
    elf.write_bytes(make_amdgpu_elf(KERNELS_META))
    srcdir = tmp / "src/kernels"
    srcdir.mkdir(parents=True)
    (srcdir / "gemv_q.hip").write_text("// fake\n")
    out_json = tmp / "c.json"
    p = run_audit("--build-dir", str(tmp / "nope"), "--compile-audit",
                  "--src-glob", str(srcdir / "*.hip"), "--hipcc", str(hipcc),
                  f"--compile-arg=--elf-src={elf}",
                  "--llvm-objdump", str(objdump), "--out", str(out_json),
                  env_extra={"MOCK_DISASM": DISASM_OUT})
    check("rc==0", p.returncode == 0, p.stderr[-400:])
    check("remark record", "compile-remark kernel record(s)" in p.stdout,
          p.stdout[-400:])
    rep = json.loads(out_json.read_text())
    by_name = {k["name"]: k for k in rep["kernels"]}
    k = by_name["_Z16moe_gemm_kernelPfPKfi"]
    check("occ from remark", k["occupancy_waves_per_simd"] == 3, str(k))
    check("vgprs from remark", k["vgprs"] == 130)
    sp = by_name["_Z16moe_spill_kernelPfPKfi"]
    check("lds from meta merge", sp["lds_bytes"] == 4096, str(sp))
    check("meta kernels merged too", len(by_name) == 4, str(by_name))


PROF_CSV = """\
Kernel_Name,Start_Timestamp,End_Timestamp,Queue_Id
_Z16moe_spill_kernelPfPKfi,1000,501000,0
_Z16moe_spill_kernelPfPKfi,600000,1100000,0
_Z13gdn_hot_kernelv,2000000,2150000,0
_other_unmatched,0,100,0
"""

PROF_TXT = """\
_Z16moe_spill_kernelPfPKfi 2.5ms
_Z12tiny_kernelf 400us
"""


def test_prof_parsers(tmp: Path) -> None:
    print("== test 8: prof parsers (csv/json/text) ==")
    csv_acc = audit.parse_prof_csv(PROF_CSV)
    check("csv entries", len(csv_acc) == 3, str(csv_acc))
    check("csv aggregation",
          csv_acc["_Z16moe_spill_kernelPfPKfi"]["time_ns"] == 1_000_000,
          str(csv_acc))
    check("csv calls",
          csv_acc["_Z16moe_spill_kernelPfPKfi"]["calls"] == 2)
    j = json.dumps({"kernel_dispatches": [
        {"name": "_Z9fused_tinyv", "start": 10, "end": 110},
        {"name": "_Z9fused_tinyv", "start": 210, "end": 260}]})
    jacc = audit.parse_prof_json(j)
    check("json nested", jacc.get("_Z9fused_tinyv", {}).get("time_ns") == 150,
          str(jacc))
    tacc = audit.parse_prof_text(PROF_TXT)
    check("txt ms", tacc["_Z16moe_spill_kernelPfPKfi"]["time_ns"] == 2.5e6,
          str(tacc))
    check("txt us", tacc["_Z12tiny_kernelf"]["time_ns"] == 4e5)


def test_prof_join(tmp: Path) -> None:
    print("== test 9: --prof end-to-end time join ==")
    build = tmp / "build9"
    build.mkdir()
    elf = make_amdgpu_elf(KERNELS_META[:2])
    (build / "exl3_ops.o").write_bytes(make_bundle(
        "hip-amdgcn-amd-amdhsa--gfx1200", elf))
    prof = tmp / "trace.csv"
    prof.write_text(PROF_CSV)
    out_json = tmp / "p.json"
    p = run_audit("--build-dir", str(build), "--out", str(out_json),
                  "--prof", str(prof), "--no-llvm")
    check("rc==0", p.returncode == 0, p.stderr[-400:])
    check("match count", "matched 2/3" in p.stdout, p.stdout[-400:])
    check("TIME col", "TIME-ms" in p.stdout)
    rep = json.loads(out_json.read_text())
    k0 = rep["kernels"][0]
    check("impact sort first", k0["name"] == "_Z16moe_spill_kernelPfPKfi",
          k0["name"])
    check("time_ms", abs(k0["time_ms"] - 1.0) < 1e-6, str(k0))
    check("calls", k0["calls"] == 2)
    check("share", abs(k0["time_share"] - 1.0 / 1.15) < 1e-3, str(k0))
    check("impact > gdn",
          k0["impact"] > rep["kernels"][1].get("impact", -1), str(rep))


def test_diff(tmp: Path) -> None:
    print("== test 10: --diff regression mode ==")
    build = tmp / "build10"
    build.mkdir()
    (build / "exl3_ops.o").write_bytes(make_amdgpu_elf(KERNELS_META[:2]))
    (build / "misc.o").write_bytes(make_amdgpu_elf(KERNELS_META[2:]))
    baseline = {
        "arch": "gfx1200",
        "kernels": [
            {"name": "_Z16moe_spill_kernelPfPKfi",
             "vgprs": 90, "sgprs": 40,
             "scratch_bytes_per_lane": 256,
             "sgpr_spill_count": 0, "vgpr_spill_count": 2,
             "lds_bytes": 4096, "register_spill": True,
             "scratch_private": True,
             "occupancy_waves_per_simd": 8},
            {"name": "_Z13gdn_hot_kernelv",
             "vgprs": 248, "sgprs": 60,
             "scratch_bytes_per_lane": 0,
             "sgpr_spill_count": 0, "vgpr_spill_count": 0,
             "lds_bytes": 8192, "register_spill": False,
             "scratch_private": False,
             "occupancy_waves_per_simd": 2},
            {"name": "_Z7gone_oldv", "vgprs": 10},
        ]}
    prev = tmp / "prev.json"
    prev.write_text(json.dumps(baseline))
    out_json = tmp / "d.json"
    # moe scratch 256->528 regressed; gdn unchanged; gone_old removed;
    # moe occupancy 8->5 regressed; tiny_kernel is new
    p = run_audit("--build-dir", str(build), "--out", str(out_json),
                  "--diff", str(prev), "--no-llvm", "--all")
    check("rc==0", p.returncode == 0, p.stderr[-400:])
    check("REGRESSED line", "REGRESSED" in p.stdout, p.stdout[-800:])
    check("scratch delta", "scratch 256->528" in p.stdout, p.stdout[-800:])
    check("occ delta", "occupancy 8->5" in p.stdout, p.stdout[-800:])
    check("vgprs delta", "vgprs 90->96" in p.stdout, p.stdout[-800:])
    check("new kernel", "1 new kernel(s)" in p.stdout, p.stdout[-800:])
    check("removed kernel", "1 removed kernel(s)" in p.stdout)
    rep = json.loads(out_json.read_text())
    check("diff in json", "diff" in rep and rep["diff"]["regressions"])
    # --diff-fail exits 1 on regression
    p2 = run_audit("--build-dir", str(build), "--out", str(tmp / "d2.json"),
                   "--diff", str(prev), "--diff-fail", "--no-llvm")
    check("diff-fail rc=1", p2.returncode == 1, str(p2.returncode))
    # identical baseline -> no regressions -> rc 0 even with --diff-fail
    p3 = run_audit("--build-dir", str(build), "--out", str(tmp / "d3.json"),
                   "--diff", str(out_json), "--diff-fail", "--no-llvm")
    check("clean diff rc=0", p3.returncode == 0, p3.stdout[-600:])
    check("no changes", "no changes" in p3.stdout, p3.stdout[-600:])


def test_cdna_agpr(tmp: Path) -> None:
    print("== test 11: AGPR shown on CDNA archs ==")
    build = tmp / "build11"
    build.mkdir()
    (build / "k.o").write_bytes(make_amdgpu_elf(KERNELS_META[2:]))
    p = run_audit("--build-dir", str(build), "--out", str(tmp / "a.json"),
                  "--arch", "gfx950", "--no-llvm", "--all")
    check("rc==0", p.returncode == 0, p.stderr[-300:])
    check("AGPR col on gfx950", "AGPR" in p.stdout)
    rep = json.loads((tmp / "a.json").read_text())
    check("json agprs on cdna", "agprs" in rep["kernels"][0])


def test_dry_run_and_help(tmp: Path) -> None:
    print("== test 12: --help / --dry-run ==")
    p = run_audit("--help")
    check("help rc0", p.returncode == 0, p.stderr[-200:])
    check("help text", "--compile-audit" in p.stdout)
    out = tmp / "dry_report.json"
    p = run_audit("--dry-run", "--build-dir", str(tmp / "buildX"),
                  "--out", str(out))
    check("dry rc0", p.returncode == 0, p.stderr[-300:])
    check("dry reports missing", "MISSING" in p.stdout, p.stdout)
    check("dry no out file", not out.exists())


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="spill_audit_test_") as td:
        tmp = Path(td)
        test_msgpack_and_elf(tmp)
        test_containers(tmp)
        test_remarks()
        test_disasm(tmp)
        test_end_to_end(tmp)
        test_compile_audit_mock(tmp)
        test_prof_parsers(tmp)
        test_prof_join(tmp)
        test_diff(tmp)
        test_cdna_agpr(tmp)
        test_dry_run_and_help(tmp)
    print(f"\n{PASS_COUNT} passed, {FAIL_COUNT} failed")
    if FAIL_COUNT == 0:
        print("ALL PASS")
    return 1 if FAIL_COUNT else 0


if __name__ == "__main__":
    sys.exit(main())
