#!/usr/bin/env python3
"""Package a DFly2 teacher export + pinned training code for Google Colab.

The Colab notebook (notebooks/dfly2_colab.ipynb) never talks to this machine:
a human uploads the directory this script writes to Google Drive and runs the
notebook by hand.  This script only prepares that directory.

Output (--out DIR):
  code_<commit12>.tar.gz   `git archive` of scripts/ at the pinned commit
                           (the C++ engine is not needed for training and is
                           not shipped)
  export.tar               the training export (uncompressed: fp16 tensors
                           barely compress); only the files training reads
  val_export.tar           optional, from --val-export-dir
  bundle_manifest.json     commit, per-file size + SHA-256, export summary,
                           written last (a complete manifest == complete
                           bundle)

Files taken from an export dir: shard_*.bin, shard_*.idx, meta.json,
shared_head.safetensors, corpus_export_log.jsonl.  Prompt files, manifests and
anything else in the export dir stay on this machine.

Refuses to build when:
  * shared_head.safetensors is missing (the student's frozen embed/lm_head
    would be random) unless --allow-no-head
  * the shard set is empty or an .idx header is unreadable
  * scripts/ at the pinned commit differs from the working tree for the
    files training uses (so the bundle runs the code you think it runs)
    unless --allow-dirty
Warns when meta.json has no pinned "teacher" block.

Standard library only.

Example:
    python3 scripts/dfly2_colab_bundle.py \\
        --export-dir run/export --val-export-dir run/export_eval \\
        --out run/colab_bundle
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import subprocess
import sys
import tarfile
from pathlib import Path

BUNDLE_FORMAT = "dfly2-colab-bundle/v1"
MANIFEST_NAME = "bundle_manifest.json"
# Files dfly2_train.py imports (directly or transitively) at the pinned commit.
TRAIN_FILES = ("scripts/dfly2_train.py", "scripts/dfly2_student_proto.py",
               "scripts/dfly2_shard_reader.py")
EXPORT_FIXED = ("meta.json", "shared_head.safetensors",
                "corpus_export_log.jsonl")


def sha256_file(path: Path, chunk: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def git(repo: Path, *args: str) -> str:
    p = subprocess.run(["git", "-C", str(repo), *args],
                       capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} failed: {p.stderr.strip()}")
    return p.stdout


def idx_records(idx: Path) -> int:
    """n_records from a DFLY2IDX header (u64 at byte 24)."""
    with open(idx, "rb") as f:
        hdr = f.read(40)
    if len(hdr) < 32 or hdr[:8] != b"DFLY2IDX":
        raise SystemExit(f"{idx}: not a DFLY2IDX shard index")
    return int.from_bytes(hdr[24:32], "little")


def export_files(export_dir: Path, allow_no_head: bool) -> tuple[list[Path], dict]:
    """Files to ship from one export dir + a summary of what they hold."""
    if not export_dir.is_dir():
        raise SystemExit(f"export dir not found: {export_dir}")
    idxs = sorted(export_dir.glob("shard_*.idx"))
    if not idxs:
        raise SystemExit(f"{export_dir}: no shard_*.idx")
    files: list[Path] = []
    records = 0
    for idx in idxs:
        bin_ = idx.with_suffix(".bin")
        if not bin_.is_file():
            raise SystemExit(f"{idx}: matching .bin missing")
        records += idx_records(idx)
        files += [bin_, idx]
    if not (export_dir / "meta.json").is_file():
        raise SystemExit(f"{export_dir}: meta.json missing")
    head = export_dir / "shared_head.safetensors"
    if not head.is_file() and not allow_no_head:
        raise SystemExit(
            f"{export_dir}: shared_head.safetensors missing — the student's "
            "frozen embed/lm_head would be random. Re-export with a uka that "
            "writes the shared head, or pass --allow-no-head (tests only).")
    for name in EXPORT_FIXED:
        p = export_dir / name
        if p.is_file():
            files.append(p)
    meta = json.loads((export_dir / "meta.json").read_text(encoding="utf-8"))
    summary = {
        "records": records,
        "shards": len(idxs),
        "has_shared_head": head.is_file(),
        "has_export_log": (export_dir / "corpus_export_log.jsonl").is_file(),
        "teacher": meta.get("teacher"),
        "bytes": sum(p.stat().st_size for p in files),
    }
    if summary["teacher"] is None:
        print(f"[bundle] WARNING: {export_dir}/meta.json has no pinned "
              "'teacher' block; train with --require-teacher-meta will refuse",
              file=sys.stderr)
    return files, summary


def write_tar(dst: Path, files: list[Path], base: Path, arc_root: str) -> None:
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with tarfile.open(tmp, "w", format=tarfile.PAX_FORMAT) as tf:
        for p in files:
            tf.add(p, arcname=f"{arc_root}/{p.relative_to(base).as_posix()}",
                   recursive=False)
    tmp.replace(dst)


def check_clean(repo: Path, commit: str) -> list[str]:
    """Training files whose working-tree content differs from the commit."""
    dirty = []
    for f in TRAIN_FILES:
        p = subprocess.run(["git", "-C", str(repo), "diff", "--quiet", commit,
                            "--", f])
        if p.returncode != 0:
            dirty.append(f)
    return dirty


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export-dir", required=True)
    ap.add_argument("--val-export-dir", default=None)
    ap.add_argument("--out", required=True, help="bundle directory to write")
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--commit", default="HEAD")
    ap.add_argument("--allow-no-head", action="store_true",
                    help="ship an export without shared_head (tests only)")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="bundle even if training scripts differ from --commit")
    args = ap.parse_args(argv)

    repo = Path(args.repo).resolve()
    commit = git(repo, "rev-parse", "--verify", f"{args.commit}^{{commit}}").strip()
    subject = git(repo, "log", "-1", "--format=%s", commit).strip()
    dirty = check_clean(repo, commit)
    if dirty and not args.allow_dirty:
        raise SystemExit(
            "working tree differs from the pinned commit for: "
            + ", ".join(dirty) + " — commit first, or pass --allow-dirty "
            "(the bundle ships the COMMITTED version)")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stale = out / MANIFEST_NAME
    if stale.exists():
        stale.unlink()          # a missing manifest marks the bundle incomplete

    code_name = f"code_{commit[:12]}.tar.gz"
    code_tmp = out / (code_name + ".tmp")
    with open(code_tmp, "wb") as f:
        p = subprocess.run(["git", "-C", str(repo), "archive", "--format=tar.gz",
                            f"--prefix=code/", commit, "scripts"],
                           stdout=f, stderr=subprocess.PIPE)
    if p.returncode != 0:
        code_tmp.unlink(missing_ok=True)
        raise SystemExit(f"git archive failed: {p.stderr.decode().strip()}")
    code_tmp.replace(out / code_name)

    files: dict[str, dict] = {code_name: {"role": "code"}}
    exports: dict[str, dict] = {}
    for role, d in (("export", args.export_dir), ("val_export", args.val_export_dir)):
        if not d:
            continue
        edir = Path(d).resolve()
        flist, summary = export_files(edir, args.allow_no_head)
        tar_name = f"{role}.tar"
        print(f"[bundle] {role}: {summary['records']} records, "
              f"{summary['shards']} shard(s), {summary['bytes'] / 1e9:.2f} GB "
              f"-> {tar_name}", flush=True)
        write_tar(out / tar_name, flist, edir, role)
        files[tar_name] = {"role": role}
        exports[role] = summary

    for name, info in files.items():
        p = out / name
        info["size"] = p.stat().st_size
        info["sha256"] = sha256_file(p)
        print(f"[bundle] {name}: {info['size'] / 1e9:.3f} GB "
              f"sha256={info['sha256'][:16]}", flush=True)

    manifest = {
        "format": BUNDLE_FORMAT,
        "created_utc": datetime.datetime.now(datetime.timezone.utc)
                         .strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit": commit,
        "commit_subject": subject,
        "code_archive": code_name,
        "files": files,
        "exports": exports,
    }
    tmp = out / (MANIFEST_NAME + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")
    tmp.replace(out / MANIFEST_NAME)
    total = sum(i["size"] for i in files.values())
    print(f"[bundle] done: {out} ({total / 1e9:.2f} GB total). Upload the whole "
          f"directory to Google Drive, then open notebooks/dfly2_colab.ipynb.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
