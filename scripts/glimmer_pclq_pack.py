"""Build a trusted local Glimmer Hybrid cache using the read-only KRT kit."""
import argparse
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("kit", "model", "pack", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--rle2", action="store_true", help="2 bpw with Option-A overlay")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("KRT verification requires assertions")
    kit, model, pack, out = (p.resolve() for p in (args.kit, args.model, args.pack, args.out))
    if out.is_relative_to(kit) or out.is_relative_to(model):
        raise ValueError("cache must be separate")
    out.mkdir()
    if shutil.disk_usage(out).free < (55_000_000_000 if args.rle2 else 48_000_000_000):
        raise OSError("insufficient space for Hybrid + dense verification cache")
    if args.rle2:
        from glimmer_pclq_rle import producer
        kit = producer(kit, model, out / "producer")
    os.environ["MODEL"] = str(model)
    os.environ["PCLQ_RT_CPU_LIB"] = str(kit / "upstream/csrc/libpclq_rt_cpu.so")
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(kit / "amd/model/code"), str(kit / "amd/real")]
    os.chdir(kit)
    import inputs as rt
    assert rt.sha(rt.table) == "a7e65e5a38ca78474ba2b680160eb4b36574442297e17212cc12a9a2a8a0418d"
    assert list(rt.names) == ["q","k","v","ag","o","gate","up","down"]
    overlay = rt.load(model / "polish_overlay.pt") if args.rle2 else None
    if args.rle2:
        assert overlay["format"] == "pclq_n16k_realpkt_polish_overlay_v1"
        assert len(overlay["layers"]) == 52

    def norm(t):
        assert t.shape == (6656,) and rt.torch.isfinite(t).all()
        return t.float().numpy().tobytes()
    with (out/"norms").open("xb") as norms, (out/"checksums").open("x") as sums, \
            subprocess.Popen([pack, out], cwd=pack.parent, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        for layer in range(52):
            data = rt.load(model/"layers"/f"L{layer:02}.pt")
            assert data["layer_idx"] == layer
            ov = overlay["layers"][layer] if overlay else None
            if args.rle2:
                assert set(ov["projs"]) == set(rt.names.values())
            for key in ("input","post_attention","pre_feedforward","post_feedforward"):
                norms.write(norm((ov or data)["norms"][key+"_layernorm"]))
            for j,key in enumerate(rt.names):
                i = layer*8+j
                seed = 961031+i
                raw, ref, rec = rt.prepare(layer,key,data,ov,out,seed)
                proc.stdin.write(struct.pack("<8I",0x46383132,len(raw),ref.size,layer,j,seed,int(args.rle2),i))
                for buf in (raw,ref):
                    proc.stdin.write(memoryview(buf).cast("B"))
                proc.stdin.flush()
                assert proc.stdout.readline() == f"OK {i}\n".encode()
                for ext in (("hy7", "i8", "z2") if args.rle2 else ("hy7", "i8")):
                    path = out/f"{i}.{ext}"
                    print(rt.sha(path), path.name, file=sums, flush=True)
                print(i, key, rec["pkt_sha256"], "strict", flush=True)
                del raw,ref
        final = (overlay["final_norm"] if overlay else
                 rt.load(model/"final_norm.pt")["model.language_model.norm.weight"])
        norms.write(norm(final))
        proc.stdin.close()
        assert proc.stdout.readline() == b"DONE 416\n" and proc.wait() == 0
    (out/"ready").write_text("UKA-Z2-1\n" if args.rle2 else "UKA-HY7-1\n")

if __name__ == "__main__":
    main()
