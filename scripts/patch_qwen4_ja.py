#!/usr/bin/env python3
"""Reversibly zero Japanese Qwen4 output rows, using only the Python standard library."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import sys
import tempfile

HEAD = "output.weight"
BACKUP_MAGIC = b"UKA-JA-NOZHLEAK\x01"
CHUNK = 8 * 1024 * 1024
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
           7: "?", 10: "Q", 11: "q", 12: "d"}

# ggml-common.h block layouts. A zero scale is finite and makes each
# scaled term zero. K-quants with an affine term need dmin = 0 too.
# For Q6_K, the packed high bits are 2 and low bits are 0, so q - 32 = 0.
ZERO_BLOCKS = {
    0: ("F32", 1, bytes(4)),
    1: ("F16", 1, bytes(2)),
    8: ("Q8_0", 32, bytes(2) + bytes(32)),              # d, qs
    12: ("Q4_K", 256, bytes(4) + bytes(12) + bytes(128)),  # d/dmin, scales, qs
    13: ("Q5_K", 256, bytes(4) + bytes(12) + bytes(32) + bytes(128)),
    14: ("Q6_K", 256, bytes(128) + b"\xaa" * 64 + bytes(16) + bytes(2)),
    23: ("IQ4_XS", 256, bytes(2) + bytes(2) + bytes(4) + bytes(128)),
    30: ("BF16", 1, bytes(2)),
}
# Layouts needed to validate neighboring tensors, without enabling writes to them.
TENSOR_LAYOUTS = {
    2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 9: (32, 36),
    10: (256, 84), 11: (256, 110), 15: (256, 292), 16: (256, 66),
    17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18),
    21: (256, 110), 22: (256, 82), 24: (1, 1), 25: (1, 2),
    26: (1, 4), 27: (1, 8), 28: (1, 8), 29: (256, 56),
    **{key: (width, len(block)) for key, (_, width, block) in ZERO_BLOCKS.items()},
}
CN_WORDS = frozenset(
    "不是 不行 也是 了一 但是 只是 可以 如果 就是 并且 或者 所以 是一 没有 然后 的一 而且 而是 能够 那是 都是".split()
)


def read_exact(file, size):
    if size < 0 or size > os.fstat(file.fileno()).st_size - file.tell():
        raise ValueError("truncated file or invalid length")
    data = file.read(size)
    if len(data) != size:
        raise ValueError("truncated file")
    return data


def unpack(file, fmt):
    return struct.unpack("<" + fmt, read_exact(file, struct.calcsize("<" + fmt)))


def read_string(file):
    return read_exact(file, unpack(file, "Q")[0])


def skip_value(file, kind):
    if kind == 8:
        file.seek(unpack(file, "Q")[0], os.SEEK_CUR)
    elif kind == 9:
        item_type, count = unpack(file, "IQ")
        if item_type == 8:
            for _ in range(count):
                skip_value(file, item_type)
        elif item_type in SCALARS:
            file.seek(struct.calcsize("<" + SCALARS[item_type]) * count, os.SEEK_CUR)
        else:
            raise ValueError(f"unsupported GGUF array type {item_type}")
    elif kind in SCALARS:
        file.seek(struct.calcsize("<" + SCALARS[kind]), os.SEEK_CUR)
    else:
        raise ValueError(f"unsupported GGUF metadata type {kind}")


@dataclass
class Shard:
    path: Path
    file: object
    split_no: int
    split_count: int
    tensors: dict
    tokens: list[bytes] | None


def parse_shard(path, file):
    if read_exact(file, 4) != b"GGUF":
        raise ValueError(f"{path}: expected little-endian GGUF")
    version, tensor_count, metadata_count = unpack(file, "IQQ")
    if version not in (2, 3):
        raise ValueError(f"{path}: unsupported GGUF version {version}")

    fields = {"general.alignment": 32, "split.no": 0, "split.count": 1}
    tokens = None
    seen = set()
    for _ in range(metadata_count):
        key = read_string(file).decode()
        if key in seen:
            raise ValueError(f"duplicate GGUF metadata key {key}")
        seen.add(key)
        kind = unpack(file, "I")[0]
        if key == "tokenizer.ggml.tokens":
            if kind != 9 or unpack(file, "I")[0] != 8:
                raise ValueError("expected a tokenizer string array")
            tokens = [read_string(file) for _ in range(unpack(file, "Q")[0])]
        elif key in fields:
            if kind not in (0, 2, 4, 10):
                raise ValueError(f"expected unsigned integer metadata for {key}")
            fields[key] = unpack(file, SCALARS[kind])[0]
        elif (key.endswith((".tie_word_embeddings", ".tied_embeddings"))
              or key == "tie_word_embeddings"):
            if kind != 7 or unpack(file, "?")[0]:
                raise ValueError("tied embeddings or invalid tying metadata")
        else:
            skip_value(file, kind)

    alignment = fields["general.alignment"]
    if not alignment or alignment & (alignment - 1):
        raise ValueError("invalid GGUF tensor alignment")
    tensors = {}
    offsets = set()
    for _ in range(tensor_count):
        name = read_string(file).decode()
        rank = unpack(file, "I")[0]
        if not 1 <= rank <= 4:
            raise ValueError(f"invalid rank for {name}")
        shape = unpack(file, "Q" * rank)
        kind, relative_offset = unpack(file, "IQ")
        if name in tensors or relative_offset in offsets:
            raise ValueError(f"duplicate tensor or aliased storage (possible tied embeddings): {name}")
        if 0 in shape or relative_offset % alignment:
            raise ValueError(f"invalid dimensions or offset for {name}")
        tensors[name] = (shape, kind, relative_offset)
        offsets.add(relative_offset)

    data_start = (file.tell() + alignment - 1) // alignment * alignment
    tensors = {name: (shape, kind, data_start + offset)
               for name, (shape, kind, offset) in tensors.items()}
    return Shard(path, file, fields["split.no"], fields["split.count"], tensors, tokens)


def shard_paths(path):
    match = re.fullmatch(r"(.*)-(\d{5})-of-(\d{5})\.gguf", path.name)
    if not match:
        return [path]
    prefix, number, count = match.groups()
    if not 1 <= int(number) <= int(count):
        raise ValueError("invalid split shard filename")
    return [path.with_name(f"{prefix}-{index:05d}-of-{count}.gguf")
            for index in range(1, int(count) + 1)]


def open_shards(stack, path, exclusive):
    paths = shard_paths(path)
    shards = []
    for index, candidate in enumerate(paths):
        file = stack.enter_context(candidate.open("rb"))
        try:
            fcntl.flock(file, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"another patch operation has locked {candidate}") from None
        shard = parse_shard(candidate, file)
        if (shard.split_no, shard.split_count) != (index, len(paths)):
            raise ValueError(f"split shard metadata mismatch: {candidate}")
        shards.append(shard)
    return shards


def non_jis_or_bopomofo(char):
    code = ord(char)
    if 0x3100 <= code <= 0x312F or 0x31A0 <= code <= 0x31BF:
        return True
    if (0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF
            or 0x20000 <= code <= 0x2FFFF or 0xF900 <= code <= 0xFAFF):
        try:
            char.encode("euc_jis_2004")
        except UnicodeEncodeError:
            return True
    return False


def select_ids(tokens):
    # Match the upstream GPT-2 byte mapping, including raw UTF-8 fallback.
    byte_order = [*range(33, 127), *range(161, 173), *range(174, 256)]
    decoder = {chr(byte): byte for byte in byte_order}
    remaining = sorted(set(range(256)).difference(byte_order))
    decoder.update({chr(256 + index): byte for index, byte in enumerate(remaining)})
    ids = []
    counts = {"non_jis": 0, "hangul": 0, "cn_words": 0}
    for index, raw in enumerate(tokens):
        try:
            token = raw.decode()
        except UnicodeDecodeError:
            continue
        try:
            token = bytes(decoder[char] for char in token).decode()
        except (KeyError, UnicodeDecodeError):
            pass
        if any(non_jis_or_bopomofo(char) for char in token):
            category = "non_jis"
        elif any(0xAC00 <= ord(char) <= 0xD7AF or 0x1100 <= ord(char) <= 0x11FF
                 or 0x3130 <= ord(char) <= 0x318F for char in token):
            category = "hangul"
        elif token.strip() in CN_WORDS:
            category = "cn_words"
        else:
            continue
        ids.append(index)
        counts[category] += 1
    return ids, counts


def make_plan(shards, expected_hash):
    heads = [shard for shard in shards if HEAD in shard.tensors]
    if not heads:
        raise ValueError("output.weight missing (possible tied embeddings)")
    if len(heads) != 1:
        raise ValueError("output.weight occurs in multiple shards")
    shard = heads[0]
    shape, kind, offset = shard.tensors[HEAD]
    if kind not in ZERO_BLOCKS:
        raise ValueError(f"unsupported output.weight quantization type {kind}")
    tokens = shards[0].tokens
    if not tokens or any(other.tokens is not None and other.tokens != tokens for other in shards):
        raise ValueError("missing tokenizer in first shard or tokenizer ID mismatch across shards")
    if len(shape) != 2 or shape[1] != len(tokens):
        raise ValueError("output.weight shape does not match tokenizer ID count")
    quant, block_width, block = ZERO_BLOCKS[kind]
    if shape[0] % block_width:
        raise ValueError("output.weight row width is not a multiple of its quant block")
    size = os.fstat(shard.file.fileno()).st_size
    previous_end = 0
    # Validate every tensor preceding the head and the head's end against its
    # successor, so no planned write can overlap another tensor.
    ordered = sorted(shard.tensors.items(), key=lambda item: item[1][2])
    for index, (name, (dims, tensor_type, start)) in enumerate(ordered):
        if tensor_type not in TENSOR_LAYOUTS:
            raise ValueError(f"unsupported tensor layout before output.weight: {name} ({tensor_type})")
        width, block_bytes = TENSOR_LAYOUTS[tensor_type]
        end = start + math.prod(dims) // width * block_bytes
        next_start = ordered[index + 1][1][2] if index + 1 < len(ordered) else size
        if dims[0] % width or start < previous_end or end > min(size, next_start):
            raise ValueError(f"invalid or overlapping tensor extent for {name}")
        if name == HEAD:
            break
        previous_end = end

    digest = hashlib.sha256()
    for raw in tokens:
        digest.update(struct.pack("<Q", len(raw)))
        digest.update(raw)
    tokenizer_hash = digest.hexdigest()
    if expected_hash is not None and expected_hash.lower() != tokenizer_hash:
        raise ValueError("tokenizer hash mismatch")
    ids, counts = select_ids(tokens)
    if not ids:
        raise ValueError("no output token rows selected")
    zero_row = block * (shape[0] // block_width)
    metadata = {
        "tensor_name": HEAD, "shape": list(shape), "quant_type": quant,
        "tokenizer_hash": tokenizer_hash, "modified_token_ids": ids,
        "byte_offsets": [offset + token_id * len(zero_row) for token_id in ids],
        "lengths": [len(zero_row)] * len(ids),
        "split_shard": {"name": shard.path.name, "index": shard.split_no, "count": shard.split_count},
        "file_size": size,
    }
    return shard, metadata, zero_row, counts


def hash_bytes(file, count, *hashes):
    while count > 0:
        data = read_exact(file, min(count, CHUNK))
        for digest in hashes:
            digest.update(data)
        count -= len(data)


def scan(file, metadata, zero_row, original_bytes=None):
    """Hash the current and projected files in one pass over the shard."""
    current, original, patched = (hashlib.sha256() for _ in range(3))
    unchanged = (current, original, patched) if original_bytes is not None else (original, patched)
    captured = bytearray()
    all_zero = True
    raw_zero = bytes(len(zero_row))
    file.seek(0)
    for index, offset in enumerate(metadata["byte_offsets"]):
        hash_bytes(file, offset - file.tell(), *unchanged)
        row = read_exact(file, len(zero_row))
        patched.update(zero_row)
        if original_bytes is None:
            original.update(row)
            captured.extend(row)
            all_zero &= row in (zero_row, raw_zero)
        else:
            current.update(row)
            start = index * len(zero_row)
            original.update(original_bytes[start:start + len(zero_row)])
    hash_bytes(file, metadata["file_size"] - file.tell(), *unchanged)
    if file.read(1):
        raise ValueError("model size changed during hashing")
    if original_bytes is None and all_zero:
        raise ValueError("selected rows are already zero; refusing to back up a patched head")
    if original_bytes is None:
        current = original
    return current.hexdigest(), original.hexdigest(), patched.hexdigest(), captured


def fsync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish_new_file(path, write):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".ja-nozhleak-",
                                     delete=False) as file:
        temp = Path(file.name)
        try:
            write(file)
            file.flush()
            os.fsync(file.fileno())
            # Atomically publish a complete file without replacing an existing one.
            os.link(temp, path)
        finally:
            temp.unlink()
    fsync_directory(path.parent)


def publish_backup(path, metadata, original_bytes):
    header = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()
    prefix = BACKUP_MAGIC + struct.pack("<Q", len(header)) + header
    checksum = hashlib.sha256(prefix)
    checksum.update(original_bytes)

    def write(file):
        file.write(prefix)
        file.write(original_bytes)
        file.write(checksum.digest())

    publish_new_file(path, write)


def gguf_string(value):
    raw = value.encode()
    return struct.pack("<Q", len(raw)) + raw


def export_head(path, shard, plan, zero_row):
    shape, kind, start = shard.tensors[HEAD]
    metadata = {
        "general.architecture": "qwen4exp",
        "uka.output_head.tokenizer_sha256": plan["tokenizer_hash"],
    }
    header = b"GGUF" + struct.pack("<IQQ", 3, 1, len(metadata))
    for key, value in metadata.items():
        header += gguf_string(key) + struct.pack("<I", 8) + gguf_string(value)
    header += gguf_string(HEAD) + struct.pack("<IQQIQ", 2, *shape, kind, 0)
    header += bytes(-len(header) % 32)

    def write(file):
        file.write(header)
        source = shard.file
        source.seek(start)

        def copy_to(end):
            while source.tell() < end:
                file.write(read_exact(source, min(CHUNK, end - source.tell())))

        for offset in plan["byte_offsets"]:
            copy_to(offset)
            file.write(zero_row)
            source.seek(len(zero_row), os.SEEK_CUR)
        copy_to(start + shape[1] * len(zero_row))

    if os.path.lexists(path):
        raise ValueError(f"export destination already exists: {path}")
    publish_new_file(path, write)


def load_backup(file, plan):
    if read_exact(file, len(BACKUP_MAGIC)) != BACKUP_MAGIC:
        raise ValueError("invalid backup format")
    length = unpack(file, "Q")[0]
    if length > 16 * 1024 * 1024:
        raise ValueError("backup metadata is too large")
    header = read_exact(file, length)
    original_bytes = read_exact(file, sum(plan["lengths"]))
    backup_checksum = read_exact(file, 32)
    checksum = hashlib.sha256(BACKUP_MAGIC + struct.pack("<Q", length) + header)
    checksum.update(original_bytes)
    if file.read(1) or checksum.digest() != backup_checksum:
        raise ValueError("backup checksum or size mismatch")
    metadata = json.loads(header)
    if not isinstance(metadata, dict):
        raise ValueError("invalid backup metadata")
    for key, expected in plan.items():
        if metadata.get(key) != expected:
            raise ValueError(f"backup {key} mismatch")
    for key in ("original_file_sha256", "patched_file_sha256"):
        if not isinstance(metadata.get(key), str) or not re.fullmatch("[0-9a-f]{64}", metadata[key]):
            raise ValueError(f"invalid backup {key}")
    return metadata, original_bytes


def write_rows(shard, plan, zero_row, original_bytes, apply, expected_hash):
    # The read-only descriptor remains locked while the writable descriptor
    # is open. Never follow a replacement path to a different inode.
    with shard.path.open("r+b", buffering=0) as file:
        if not os.path.samestat(os.fstat(file.fileno()), os.fstat(shard.file.fileno())):
            raise ValueError("model path was replaced during the operation")
        width = len(zero_row)
        for index, offset in enumerate(plan["byte_offsets"]):
            row = zero_row if apply else original_bytes[index * width:(index + 1) * width]
            if os.pwrite(file.fileno(), row, offset) != width:
                raise OSError("short model write; use --restore to recover")
        os.fsync(file.fileno())
        digest = hashlib.sha256()
        hash_bytes(file, plan["file_size"], digest)
        if file.read(1) or digest.hexdigest() != expected_hash:
            raise ValueError("model SHA-256 after writing differs from the backup")


def run(args, stack):
    shards = open_shards(stack, args.model.absolute(), args.operation in ("backup", "apply", "restore"))
    shard, plan, zero_row, counts = make_plan(shards, args.expected_tokenizer_hash)
    if args.operation == "dry_run":
        print(json.dumps({
            "shards": [{"path": str(s.path), "has_output_weight": HEAD in s.tensors,
                        "has_token_embedding": "token_embd.weight" in s.tensors} for s in shards],
            "tensor_name": HEAD, "shape": plan["shape"], "quant_type": plan["quant_type"],
            "tensor_offset": shard.tensors[HEAD][2], "row_bytes": len(zero_row),
            "tokenizer_hash": plan["tokenizer_hash"], "selected_rows": len(plan["modified_token_ids"]),
            "selection_counts": counts, "backup_payload_bytes": sum(plan["lengths"]),
        }, indent=2))
        return

    if args.export_head is not None:
        export_head(args.export_head, shard, plan, zero_row)
        print(f"Exported patched {HEAD} to {args.export_head}")
        return

    path = args.backup_file or shard.path.with_name(shard.path.name + ".ja-nozhleak.bak")
    if args.operation == "backup":
        if os.path.lexists(path):
            raise ValueError(f"backup already exists: {path}")
        _, original, patched, original_bytes = scan(shard.file, plan, zero_row)
        plan.update(original_file_sha256=original, patched_file_sha256=patched)
        publish_backup(path, plan, original_bytes)
        print(f"Backup saved to {path}")
        return

    with path.open("rb") as backup:
        if not stat.S_ISREG(os.fstat(backup.fileno()).st_mode):
            raise ValueError("backup must be a regular file")
        metadata, original_bytes = load_backup(backup, plan)
        if args.operation in ("apply", "restore"):
            os.fsync(backup.fileno())
            fsync_directory(path.parent)
    current, original, patched, _ = scan(shard.file, plan, zero_row, original_bytes)
    if (original, patched) != (metadata["original_file_sha256"], metadata["patched_file_sha256"]):
        raise ValueError("model differs outside the backed-up ranges or the patch layout has changed")

    if args.operation == "verify":
        if current == patched:
            print(f"Verified patched file SHA-256 {current}")
        elif current == original:
            print(f"Verified original file SHA-256 {current}")
        else:
            raise ValueError("model has incomplete or damaged patch rows; use --restore")
    elif args.operation == "apply":
        if current == patched:
            raise ValueError("patch already applied")
        if current != original:
            raise ValueError("model has incomplete or damaged patch rows; use --restore")
        write_rows(shard, plan, zero_row, original_bytes, True, patched)
        print(f"Applied and verified patched file SHA-256 {patched}")
    elif current == original:
        print(f"Verified already restored file SHA-256 {original}")
    else:
        write_rows(shard, plan, zero_row, original_bytes, False, original)
        print(f"Restored and verified original file SHA-256 {original}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="GGUF file or any shard in a numbered split")
    operations = parser.add_mutually_exclusive_group(required=True)
    for option, help_text in (
        ("dry-run", "inspect headers and report the patch plan"),
        ("backup", "save only selected original rows and metadata"),
        ("apply", "zero rows in place after checking a durable backup"),
        ("verify", "check whether the model matches the original or patched SHA-256"),
        ("restore", "restore the original bytes, including after interrupted writes"),
    ):
        operations.add_argument("--" + option, action="store_const", dest="operation",
                                const=option.replace("-", "_"), help=help_text)
    operations.add_argument("--export-head", type=Path, metavar="GGUF",
                            help="export only the patched output head to a new GGUF")
    parser.add_argument("--backup-file", type=Path, help="override the sidecar path")
    parser.add_argument("--expected-tokenizer-hash", help="require this ordered token SHA-256")
    args = parser.parse_args(argv)
    try:
        with ExitStack() as stack:
            run(args, stack)
    except (OSError, ValueError, OverflowError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
