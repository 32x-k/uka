#!/usr/bin/env python3
"""CPU-only end-to-end tests for the reversible GGUF head patch."""

import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import patch_qwen4_ja as patcher

SCRIPT = Path(patcher.__file__).resolve()
TOKENS = ["日本", " 不是 ", "한글", "ㄅ", "hello", "é", "粵"]
SELECTED = {1, 2, 3, 6}
HALF = struct.pack("<e", 0.75)
# width per block, sample block with nonzero finite dequantized values.
SAMPLES = {
    0: (1, struct.pack("<f", 0.75)),
    1: (1, HALF),
    8: (32, HALF + bytes(range(32))),
    12: (256, HALF + HALF + b"\x41" * 12 + b"\x33" * 128),
    13: (256, HALF + HALF + b"\x41" * 12 + b"\x55" * 32 + b"\x33" * 128),
    14: (256, b"\x33" * 128 + b"\x55" * 64 + b"\x03" * 16 + HALF),
    23: (256, HALF + b"\x55" * 6 + b"\x33" * 128),
    30: (1, b"\x40\x3f"),
}


def string(value):
    raw = value.encode()
    return struct.pack("<Q", len(raw)) + raw


def array(tokens):
    return struct.pack("<IIQ", 9, 8, len(tokens)) + b"".join(map(string, tokens))


def fixture(path, kind=14, *, tokens=TOKENS, head=True, alias=False, tied=False,
            split=None, bad_shape=False, bad_width=False, overlapping=False):
    alignment = 64
    block_width, block = SAMPLES.get(kind, (256, SAMPLES[14][1]))
    width = block_width * 2
    row = block * 2
    embedding = b"\x31" * (4 * width * len(TOKENS))
    trunk = b"\xf7" * 64
    output_offset = (len(embedding) + alignment - 1) // alignment * alignment
    data = embedding + bytes(output_offset - len(embedding))
    tensors = [("token_embd.weight", (width, len(TOKENS)), 0, 0)]
    if head:
        tensors.append(("output.weight", (width - bad_width, len(TOKENS) - bad_shape),
                        kind, 0 if alias else output_offset - alignment if overlapping else output_offset))
        data += row * len(TOKENS)
    trunk_offset = (len(data) + alignment - 1) // alignment * alignment
    data += bytes(trunk_offset - len(data)) + trunk
    tensors.append(("blk.0.weight", (16,), 0, trunk_offset))
    metadata = {"general.alignment": struct.pack("<II", 4, alignment)}
    if tokens is not None:
        metadata["tokenizer.ggml.tokens"] = array(tokens)
    if tied:
        metadata["qwen4exp.tie_word_embeddings"] = struct.pack("<I?", 7, True)
    if split is not None:
        metadata["split.no"] = struct.pack("<IH", 2, split)
        metadata["split.count"] = struct.pack("<IH", 2, 2)
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata))
    for key, value in metadata.items():
        header += string(key) + value
    for name, shape, dtype, offset in tensors:
        header += string(name) + struct.pack("<I" + "Q" * len(shape) + "IQ",
                                            len(shape), *shape, dtype, offset)
    header += bytes(-len(header) % alignment)
    path.write_bytes(header + data)
    return len(header) + output_offset, row


def half(block, offset=0):
    return struct.unpack_from("<e", block, offset)[0]


def decoded_block(kind, block):
    """Reference decoding using GGML's layout and arithmetic."""
    if kind in (0, 1):
        return list(struct.unpack("<f" if kind == 0 else "<e", block))
    if kind == 30:
        return list(struct.unpack("<f", bytes(2) + block))
    if kind == 8:
        return [half(block) * q for q in struct.unpack_from("<32b", block, 2)]
    if kind in (12, 13):
        d, dmin = struct.unpack_from("<ee", block)
        scales = block[4:16]
        values = []
        for group in range(8):
            if group < 4:
                scale, minimum = scales[group] & 63, scales[group + 4] & 63
            else:
                packed = scales[group + 4]
                scale = (packed & 15) | ((scales[group - 4] >> 6) << 4)
                minimum = (packed >> 4) | ((scales[group] >> 6) << 4)
            for column in range(32):
                low_offset = 16 if kind == 12 else 48
                q = (block[low_offset + group // 2 * 32 + column] >> (4 * (group % 2))) & 15
                if kind == 13:
                    q |= ((block[16 + column] >> group) & 1) << 4
                values.append(d * scale * q - dmin * minimum)
        return values
    if kind == 23:
        table = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
        high = struct.unpack_from("<H", block, 2)[0]
        values = []
        for group in range(8):
            low = (block[4 + group // 2] >> (4 * (group % 2))) & 15
            scale = low + (((high >> (2 * group)) & 3) << 4) - 32
            for column in range(32):
                packed = block[8 + group * 16 + column % 16]
                values.append(half(block) * scale * table[(packed >> (4 * (column // 16))) & 15])
        return values
    d = half(block, 208)
    scales = struct.unpack_from("<16b", block, 192)
    values = []
    for group in range(8):
        for column in range(32):
            low = block[group // 4 * 64 + group % 2 * 32 + column]
            high = block[128 + group // 4 * 32 + column]
            q = ((low >> (4 * (group % 4 // 2))) & 15) | (((high >> (2 * (group % 4))) & 3) << 4)
            values.append(d * scales[group * 2 + column // 16] * (q - 32))
    return values


class PatchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = self.root / "model.gguf"
        self.backup = self.root / "rows.bak"

    def cli(self, operation, expected_error=None, model=None, extra=()):
        result = subprocess.run(
            [sys.executable, str(SCRIPT), str(model or self.model),
             "--backup-file", str(self.backup), operation, *extra], capture_output=True, text=True,
        )
        if expected_error:
            self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
            self.assertIn(expected_error, result.stderr)
        else:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    def test_round_trip_all_quantizations(self):
        for kind, (block_width, block) in SAMPLES.items():
            with self.subTest(kind=kind):
                offset, row = fixture(self.model, kind)
                original = self.model.read_bytes()
                plan = json.loads(self.cli("--dry-run"))
                self.assertEqual(plan["selected_rows"], len(SELECTED))
                self.assertEqual(plan["backup_payload_bytes"], len(SELECTED) * len(row))
                self.assertFalse(self.backup.exists())
                self.cli("--apply", "No such file")
                self.cli("--backup")
                magic_len = len(patcher.BACKUP_MAGIC)
                backup_bytes = self.backup.read_bytes()
                json_size = struct.unpack_from("<Q", backup_bytes, magic_len)[0]
                payload_offset = magic_len + 8 + json_size
                meta = json.loads(backup_bytes[magic_len + 8:payload_offset])
                self.assertEqual(meta["modified_token_ids"], sorted(SELECTED))
                self.assertEqual(backup_bytes[payload_offset:-32], row * len(SELECTED))
                self.assertEqual(hashlib.sha256(backup_bytes[:-32]).digest(), backup_bytes[-32:])
                self.assertEqual(self.model.read_bytes(), original)
                self.assertIn("Verified original", self.cli("--verify"))
                self.cli("--apply")
                self.assertIn("Verified patched", self.cli("--verify"))
                self.cli("--apply", "already applied")
                patched = self.model.read_bytes()
                masked = bytearray(patched)
                self.assertTrue(any(decoded_block(kind, block)))
                for token_id in SELECTED:
                    start = offset + token_id * len(row)
                    for index in range(start, start + len(row), len(block)):
                        self.assertEqual(decoded_block(kind, patched[index:index + len(block)]),
                                         [0.0] * block_width)
                    masked[start:start + len(row)] = row
                self.assertEqual(masked, original)
                self.cli("--restore")
                self.assertEqual(hashlib.sha256(self.model.read_bytes()).hexdigest(),
                                 meta["original_file_sha256"])
                self.assertIn("Verified original", self.cli("--verify"))
                self.backup.unlink()

    def test_export_head_keeps_source_untouched(self):
        first = self.root / "export-00001-of-00002.gguf"
        second = self.root / "export-00002-of-00002.gguf"
        fixture(first, head=False, split=0)
        _, row = fixture(second, 14, tokens=None, split=1)
        original = [file.read_bytes() for file in (first, second)]
        target = self.root / "output-head-ja.gguf"

        self.cli("--export-head", model=first, extra=(str(target),))
        with target.open("rb") as file:
            head = patcher.parse_shard(target, file)
            self.assertEqual(set(head.tensors), {"output.weight"})
            self.assertEqual(head.split_count, 1)
            shape, kind, offset = head.tensors["output.weight"]
            self.assertEqual((shape, kind), ((512, len(TOKENS)), 14))
            file.seek(offset)
            for token_id in range(len(TOKENS)):
                result = file.read(len(row))
                if token_id in SELECTED:
                    self.assertEqual(decoded_block(kind, result[:len(row) // 2]), [0.0] * 256)
                    self.assertEqual(decoded_block(kind, result[len(row) // 2:]), [0.0] * 256)
                else:
                    self.assertEqual(result, row)
            self.assertEqual(file.read(), b"")
        self.assertEqual([file.read_bytes() for file in (first, second)], original)
        self.assertFalse(self.backup.exists())
        exported = target.read_bytes()
        self.cli("--export-head", "destination already exists", model=second, extra=(str(target),))
        self.cli("--export-head", "destination already exists", model=first, extra=(str(second),))
        self.assertEqual(target.read_bytes(), exported)
        self.assertEqual(second.read_bytes(), original[1])

    def test_rejections(self):
        for kwargs, error in [
            ({"head": False}, "possible tied embeddings"),
            ({"alias": True}, "possible tied embeddings"),
            ({"tied": True}, "tied embeddings"),
            ({"kind": 2}, "unsupported output.weight"),
            ({"overlapping": True}, "overlapping tensor extent"),
            ({"bad_shape": True}, "tokenizer ID count"),
            ({"bad_width": True}, "multiple of its quant block"),
        ]:
            with self.subTest(kwargs=kwargs):
                fixture(self.model, **kwargs)
                self.cli("--backup", error)
                self.assertFalse(self.backup.exists())

    def test_tokenizer_mismatch(self):
        fixture(self.model)
        self.cli("--dry-run", "tokenizer hash mismatch",
                 extra=("--expected-tokenizer-hash", "0" * 64))
        self.cli("--backup")
        fixture(self.model, tokens=[TOKENS[1], TOKENS[0], *TOKENS[2:]])
        changed = self.model.read_bytes()
        self.cli("--apply", "backup tokenizer_hash mismatch")
        self.assertEqual(self.model.read_bytes(), changed)

    def test_interrupted_write(self):
        fixture(self.model)
        original = self.model.read_bytes()
        self.cli("--backup")
        pwrite = os.pwrite

        def short_write(fd, data, offset):
            return pwrite(fd, data[:len(data) // 2], offset)

        with patch.object(patcher.os, "pwrite", short_write):
            self.assertEqual(patcher.main([str(self.model), "--apply", "--backup-file",
                                           str(self.backup)]), 1)
        self.assertNotEqual(self.model.read_bytes(), original)
        self.cli("--verify", "incomplete")
        self.cli("--apply", "incomplete")
        self.cli("--restore")
        self.assertEqual(self.model.read_bytes(), original)
        self.cli("--restore")

    def test_backup_and_model_corruption(self):
        fixture(self.model)
        self.cli("--backup")
        backup = self.backup.read_bytes()
        self.backup.write_bytes(backup[:-1] + bytes([backup[-1] ^ 1]))
        self.cli("--apply", "checksum")
        self.backup.write_bytes(backup)
        self.cli("--apply")
        model = self.model.read_bytes()
        damaged = model[:-1] + bytes([model[-1] ^ 1])
        self.model.write_bytes(damaged)
        self.cli("--restore", "differs outside")
        self.assertEqual(self.model.read_bytes(), damaged)

    def test_split_head_on_second_shard(self):
        first = self.root / "model-00001-of-00002.gguf"
        second = self.root / "model-00002-of-00002.gguf"
        fixture(first, head=False, split=0)
        fixture(second, tokens=None, split=1)
        first_original, second_original = first.read_bytes(), second.read_bytes()
        self.cli("--backup", model=second)
        self.cli("--apply", model=first)
        self.assertEqual(first.read_bytes(), first_original)
        self.assertNotEqual(second.read_bytes(), second_original)
        self.cli("--restore", model=second)
        self.assertEqual(second.read_bytes(), second_original)
        fixture(second, tokens=list(reversed(TOKENS)), split=1)
        self.cli("--dry-run", "tokenizer ID mismatch across shards", model=first)

    def test_upstream_selection_byte_encoding(self):
        order = [*range(33, 127), *range(161, 173), *range(174, 256)]
        mapping = {b: chr(b) for b in order}
        for index, b in enumerate(sorted(set(range(256)) - set(order))):
            mapping[b] = chr(256 + index)
        encoded = ["".join(mapping[b] for b in token.encode()).encode() for token in TOKENS]
        for tokens in (list(map(str.encode, TOKENS)), encoded):
            self.assertEqual(patcher.select_ids(tokens),
                             (sorted(SELECTED), {"non_jis": 2, "hangul": 1, "cn_words": 1}))


if __name__ == "__main__":
    unittest.main()
