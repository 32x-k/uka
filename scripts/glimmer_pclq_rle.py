"""Prepare a private KRT producer for 2-bit archives and uka Hybrid packing."""
import hashlib
from pathlib import Path
import shutil
import subprocess
import struct

TABLE = "58e48c3009992f28d62138d9685f01d08601406740f4c5714bb8f9df36835e42"


def verified(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"unexpected KRT input {path}")
    return data


def producer(kit: Path, model: Path, dest: Path):
    # Keep archive decoding untouched. Only the two G2 writer calls need
    # a distinct stream spec, since upstream normally reuses the input spec.
    code = kit / "amd/model/code"
    table = model / "pclq_n16k_2p00b.bin"
    verified(table, TABLE)
    g2 = kit / "tables/pclq_n16k_4p00b.bin"
    spec = struct.unpack_from("<11i", verified(g2,
        "a7e65e5a38ca78474ba2b680160eb4b36574442297e17212cc12a9a2a8a0418d"), 40)
    src = verified(code / "pclq_rt_transcode_cpu.cpp",
        "b74e1e70a6222097ded07b6e2e4b98d255ace402e3369fcf53559dab28576560").decode()
    fmt = verified(code / "pclq_rt_format.py",
        "320d150747b399ca993142d73786fcc82d4ba13a14a2f3913645a39cf259d703").decode()
    for folder in ("tables", "upstream/csrc", "amd/model/code", "amd/real"):
        (dest / folder).mkdir(parents=True)
    for p in (table, g2):
        shutil.copy(p, dest / "tables")
    shutil.copy(kit / "export.py", dest)
    for name in ("pclq_tables.py", "pclq_math.py"):
        shutil.copy(code / name, dest / "amd/model/code")
    writer = "StreamSpec{" + ",".join(map(str, spec)) + "}"
    for lane in ("va", "vb"):
        call = f"encode_group_stream_u32({lane}, 256, "
        src = src.replace(call + "sp0,", call + writer + ",")
    cpp = dest / "writer.cpp"
    cpp.write_text(src)
    subprocess.run(["g++", "-O3", "-shared", "-fPIC", "-fopenmp", "-ffp-contract=off",
                    str(cpp), "-o", str(dest / "upstream/csrc/libpclq_rt_cpu.so")], check=True)
    # G2 is a temporary entropy code only. Keep the original delta, masks,
    # RMS, outliers and rotation. Allow room for the larger intermediate.
    fmt = fmt.replace("build_modal_rt_tables(table, modal_di)",
                      "build_modal_rt_tables(get_archive_table(4., tables_dir), modal_di)")
    fmt = fmt.replace('int(table["total_bytes"] * 1.35)', '16384')
    (dest / "amd/model/code/pclq_rt_format.py").write_text(fmt)
    inputs = verified(kit / "amd/real/inputs.py",
        "196b7f834ff52ca9306d326c093c5371eed308aba186936ccf0c5cdf80556cf9").decode()
    inputs = inputs.replace("get_archive_table(4.,tables)", "get_archive_table(2.,tables)")
    inputs = inputs.replace("d['rate']==4.", "d['rate']==2.")
    (dest / "amd/real/inputs.py").write_text(inputs)
    return dest
