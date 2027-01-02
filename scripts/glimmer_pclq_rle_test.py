"""CPU smoke test with the actual KRT kit and 2 bpw checkpoint."""
import argparse
import os
from pathlib import Path
import sys
import tempfile

from glimmer_pclq_rle import producer, verified, TABLE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("KRT verification requires assertions")
    model = args.model.resolve()
    with tempfile.TemporaryDirectory(dir=args.work.resolve()) as root:
        out = Path(root)
        bad = out / "corrupt.bin"
        bad.write_bytes(b"truncated")
        try:
            verified(bad, TABLE)
        except ValueError:
            pass
        else:
            raise AssertionError("corrupt table accepted")
        kit = producer(args.kit.resolve(), model, out / "kit")
        os.environ["MODEL"] = str(model)
        os.environ["PCLQ_RT_CPU_LIB"] = str(kit / "upstream/csrc/libpclq_rt_cpu.so")
        sys.path[:0] = [str(kit / "amd/model/code"), str(kit / "amd/real")]
        previous = Path.cwd()
        try:
            os.chdir(kit)
            import inputs as rt
            layer = rt.load(model / "layers/L00.pt")
            overlay = rt.load(model / "polish_overlay.pt")["layers"][0]
            for key in ("k", "q"):
                records = [rt.prepare(0, key, layer, ov, out, 961031)[2]
                           for ov in (None, overlay)]
                plain, polished = records
                assert all(r["archive_fp32_bitwise"] for r in records)
                assert plain["pkt_sha256"] == polished["pkt_sha256"]
                assert plain["ref_sha256"] != polished["ref_sha256"]
                print(key, "plain and overlay bitwise verified", plain["weights"])
        finally:
            os.chdir(previous)


if __name__ == "__main__":
    main()
